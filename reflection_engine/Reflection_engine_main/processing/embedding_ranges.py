"""Durable physical requests underneath a fixed logical embedding batch."""
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
import sqlite3

import numpy as np

from ..llm.provider_recovery import ProviderPaused
from ..reflection_failure import ReflectionFailure, failure_ui_copy


def pause(code, calls, *, status=None):
    raise ProviderPaused(ReflectionFailure(
        code, "consolidation", code != "semantic_embedding_checkpoint_corrupt",
        failure_ui_copy(code)[1], f"stage=semantic_embedding;provider_status={status}",
        actual_provider_calls=calls,
    ))


async def embed_ranges(path, *, identity, batch, labels, policy, invoke, limiter,
                       validate, check=None, renewal=0, approve_uncertain=False, limit=31):
    """One row per physical attempt. SQLite commits the vector and acceptance together."""
    calls = 0
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("""CREATE TABLE IF NOT EXISTS requests(
          id INTEGER PRIMARY KEY, identity TEXT, batch INTEGER, lo INTEGER, hi INTEGER,
          model TEXT, state TEXT, status INTEGER, extra INTEGER, epoch INTEGER,
          digest TEXT, vectors BLOB)""")
        db.execute("CREATE INDEX IF NOT EXISTS ranges ON requests(identity,batch,lo,hi,id)")
        epoch = max(renewal, db.execute("SELECT coalesce(max(epoch),0) FROM requests").fetchone()[0])
        key = (identity, batch)
        query = " FROM requests WHERE identity=? AND batch=? AND lo=? AND hi=?"
        def count():
            return db.execute("SELECT count(*) FROM requests WHERE identity=? AND batch=?", key).fetchone()[0]

        async def part(lo, hi):
            nonlocal calls
            args = (*key, lo, hi)
            root = lo == 0 and hi == len(labels)
            def checksum(data):
                header = json.dumps([*args, policy.openrouter_model, policy.dimension]).encode()
                return sha256(header + data).hexdigest()
            history = db.execute("SELECT state,model,digest,vectors" + query + " ORDER BY id DESC LIMIT 1", args).fetchone()
            if history:
                state, model, digest, data = history
                if state not in {"accepted", "reserved", "split", "retry", "failed", "minimum"} or model != policy.openrouter_model:
                    pause("semantic_embedding_checkpoint_corrupt", calls)
                if state == "accepted":
                    if (data is None or len(data) != (hi-lo)*policy.dimension*4
                            or checksum(data) != digest):
                        pause("semantic_embedding_checkpoint_corrupt", calls)
                    return np.frombuffer(data, dtype="<f4").reshape(hi-lo, policy.dimension)
                if state == "reserved" and not approve_uncertain:
                    pause("embedding_uncertain", calls)
                if state == "split":
                    mid = lo + (hi-lo+1)//2
                    return np.concatenate([await part(lo, mid), await part(mid, hi)])
            async def dispatch():
                nonlocal calls
                if check:
                    check()
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    extra = int(not root or bool(count()))
                    if extra and db.execute("SELECT count(*) FROM requests WHERE extra=1 AND epoch=?", (epoch,)).fetchone()[0] >= limit:
                        pause("embedding_budget", calls)
                    row = db.execute("""INSERT INTO requests(identity,batch,lo,hi,model,state,extra,epoch)
                        VALUES(?,?,?,?,?,'reserved',?,?)""", (*args, policy.openrouter_model, extra, epoch)).lastrowid
                calls += 1
                try:
                    raw = await invoke(labels[lo:hi])
                    vectors = validate(raw, expected_count=hi-lo, dimension=policy.dimension)
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    split = status == 400 and not getattr(exc, "configuration_error", False)
                    state = "failed"
                    if split:
                        if hi-lo <= 25:
                            state = "minimum"
                        elif root and not db.execute("SELECT 1" + query + " AND state='retry'", args).fetchone():
                            state = "retry"
                        else:
                            state = "split"
                    with db:
                        db.execute("UPDATE requests SET state=?,status=? WHERE id=?", (state,status,row))
                    if split:
                        return state
                    raise
                data = vectors.astype("<f4", copy=False).tobytes()
                with db:
                    db.execute("UPDATE requests SET state='accepted',digest=?,vectors=? WHERE id=?",
                               (checksum(data), data, row))
                return vectors
            try:
                value, _ = await limiter.invoke(dispatch, request_context={
                    "stage": "semantic_embedding", "batch_id": f"EMBED-B{batch:06d}-{lo}-{hi}"})
            except ProviderPaused as exc:
                raise ProviderPaused(replace(exc.failure, actual_provider_calls=calls)) from exc
            except Exception as exc:
                # Include malformed responses and transport retries in logical totals.
                exc.embedding_dispatches = calls
                exc.embedding_batch_total = count()
                raise
            if isinstance(value, str):
                limiter.record_result(success=False)
                if value == "minimum":
                    pause("embedding_minimum", calls, status=400)
                limiter.record_retry()
                return await part(lo, hi)
            return value

        result = await part(0, len(labels))
        return result, calls, count()


def release_ranges(path, identity, batch):
    # The logical checkpoint has already been fsynced. Keep the dispatch audit.
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("UPDATE requests SET vectors=NULL,state='published' WHERE identity=? AND batch=? AND state='accepted'",
                   (identity,batch))
