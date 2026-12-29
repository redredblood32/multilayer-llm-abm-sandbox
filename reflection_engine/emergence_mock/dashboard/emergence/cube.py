import base64
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from .metrics import entropy
from .origin import classify, NAMES
from .identity import agent_token, typed_identity_token, sorted_agents
from .eligibility import eligibility
from .loader import DataError


@dataclass
class Scope:
    obs: dict
    rows: list
    steps: list
    by_node: dict

    def window(self, node, step, cumulative):
        if not self.steps or not isinstance(step, int) or isinstance(step, bool) or not 0 <= step < len(self.steps):
            raise DataError('Selected time step is unavailable in the current population.')
        end = self.steps[step]
        def match(item):
            return item["step"] <= end if cumulative else item["step"] == end
        rows = [self.rows[i] for i in self.by_node.get(node, ()) if match(self.rows[i])]
        return rows, sorted_agents(o["agent"] for o in self.obs.values() if match(o))


def scope(run, ladder, cohort, filters, rules):
    def matches(row, field, choices):
        if not choices:
            return True
        if field == "agent":
            # Legacy raw filters and UI token filters have separate fields. A
            # raw string such as 'int:1' is a valid ID, not the token for ID 1.
            return any(
                typed_identity_token(row["agent"]) == typed_identity_token(value) for value in choices)
        if field == "agent_token":
            return agent_token(row) in choices
        return row[field] in choices
    obs = {k:o for k,o in run.observations.items() if o["type"] == cohort and
           all(matches(o, field, choices) for field, choices in filters.items())}
    rows, by_node = [], defaultdict(list)
    for r in run.mentions:
        if r["obs"] not in obs:
            continue
        path = ladder.paths.get((r["topic"], r["inventory"]))
        if path is None:  # An unavailable optional hierarchy leaves Cohorts usable.
            continue
        for key in path:
            by_node[key].append(len(rows))
        rows.append(dict(**r, origin=classify(r["source"],r["sender"],r["agent"],run.agents,rules)))
    return Scope(obs, rows, sorted({o["step"] for o in obs.values()}), by_node)


def packed(payload):
    raw = json.dumps(payload, separators=(",",":"), ensure_ascii=False, allow_nan=False).encode()
    return base64.b64encode(gzip.compress(raw, compresslevel=1, mtime=0)).decode()


def timeline(s, run_id, cohort, display, identity):
    """Selection identity and coverage without constructing the dense Plane."""
    cumulative = display["time_mode"] == "cumulative"
    present, statuses = set(), []
    by_step = defaultdict(list)
    for row in s.obs.values():
        by_step[row["step"]].append(row)
    denominators, phases, sparse, semantic = [], [], [], []
    for step in s.steps:
        rows = by_step[step]
        instant = {agent_token(row) for row in rows}
        present = present | instant if cumulative else instant
        denominators.append(len(present))
        sparse.append(len(instant) < 5)
        phases.append(Counter(row["phase"] for row in rows))
        statuses = statuses + [eligibility(row) for row in rows] if cumulative else [eligibility(row) for row in rows]
        semantic.append(dict(scoped=len(statuses), frozen=sum(a["status"] == "frozen" for a in statuses),
                             unknown=sum(a["status"] == "unknown" for a in statuses),
                             excluded=sum(not a["eligible"] for a in statuses)))
    labels = [str(p) if sum(a == p for a, b in s.steps) == 1 else f"{p} · tick {tick}" for p, tick in s.steps]
    return dict(payload_id=hashlib.sha256(json.dumps([identity,display], sort_keys=True).encode()).hexdigest(),
                run=dict(run_id=run_id, agent_type=cohort, observations=len(s.obs),
                         agents=len({agent_token(row) for row in s.obs.values()})),
                time=dict(labels=labels, steps=s.steps, mode=display["time_mode"],
                          agents_present=denominators, few_agents=[n < 5 for n in denominators],
                          sparse_step=sparse, phase=phases, semantic_coverage=semantic), series={})


def build(s, ladder, run_id, cohort, display, identity):
    steps = {t:i for i,t in enumerate(s.steps)}
    agents = {token:i for i,token in enumerate(sorted({agent_token(o) for o in s.obs.values()}))}
    nodes = [dict(n, children=[c for c in n["children"] if c in s.by_node])
             for n in ladder.nodes.values() if n["id"] in s.by_node]
    index = {n["id"]:i for i,n in enumerate(nodes)}
    shape = (len(nodes), len(steps))
    origins = np.zeros((*shape, len(NAMES)), dtype=np.int32)
    carriers = defaultdict(Counter)
    signed = np.zeros(shape, dtype=np.int32)
    origin_index = {k:i for i,k in enumerate(NAMES)}
    for r in s.rows:
        t, a, origin = steps[r["step"]], agents[agent_token(r)], origin_index[r["origin"]]
        feeling = {"positive":1, "negative":-1}.get(r["direction"],0)
        for key in ladder.paths[r["topic"],r["inventory"]]:
            i = index[key]
            origins[i,t,origin] += 1
            carriers[i,t][a] += 1
            signed[i,t] += feeling
    per_step = origins.sum(axis=2)
    cumulative = display["time_mode"] == "cumulative"
    carrier_n, effective_n = np.zeros(shape, dtype=np.int32), np.zeros(shape)
    for i in range(len(nodes)):
        accumulated = Counter()
        for t in range(len(steps)):
            counts = carriers.get((i,t), Counter())
            if cumulative:
                accumulated.update(counts)
                counts = accumulated
            carrier_n[i,t] = len(counts)
            effective_n[i,t] = 2**entropy(list(counts.values())) if counts else 0
    if display["time_mode"] == "cumulative":
        origins, signed = [a.cumsum(axis=1) for a in (origins,signed)]
    metadata = timeline(s, run_id, cohort, display, identity)
    denominator = np.asarray(metadata["time"]["agents_present"])
    ns = origins.sum(axis=2)
    safe = np.maximum(ns,1)
    series = {"n":ns.tolist(), "instant":per_step.tolist(), "carriers":carrier_n.tolist(),
              "origin":origins[:,:,:4].tolist()}
    axes = dict(x_made=(origins[:,:,2]+origins[:,:,3])*100/safe, x_peer=origins[:,:,3]*100/safe,
        y_share=carrier_n*100/np.maximum(denominator,1), y_even=effective_n*100/np.maximum(denominator,1), feeling=signed/safe)
    for key, array in axes.items():
        series[key] = np.where(ns > 0, array.round(4).astype(object), None).tolist()
    return dict(payload_id=metadata["payload_id"],
        run=dict(run_id=run_id, agent_type=cohort, observations=len(s.obs), agents=len(agents),
                 mentions=len(s.rows),peer_mentions=sum(r["origin"]=="peer" for r in s.rows)),
        nodes=nodes, series={key:{field:values[i] for field,values in series.items()} for key,i in index.items()},
        time=metadata["time"],
        display=display)

