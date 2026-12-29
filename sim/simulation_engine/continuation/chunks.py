"""Content-checked checkpoint graphs. No mutation flags or live-object cache.

Only canonical *bytes* are cached. Every live value is observed on each capture.
Temporary staging is disposable; only the owner's main-DB transaction publishes
nodes. Reference pages never contain old record payloads. No in-run node GC.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
import hashlib
import json
import pickle
import re
import sys
from typing import Any

from .codecs import (CODEC_SCHEMA_VERSION, CodecError, canonical_json_bytes,
                     decode_value, digest_value, encode_value, _stable_sorted)
from .provider import StateIntegrityError

FORMAT = 'chunked_v1'
MAX_NODE_BYTES = 64 * 1024
TAIL_REFS = 16
BRANCH_REFS = 128
CACHE_BYTES = 64 * 1024 * 1024
_PREFIX = (FORMAT + ':' + CODEC_SCHEMA_VERSION + ':').encode()
_HASH = re.compile(r'[0-9a-f]{64}\Z')
_UNPARSED = object()
_STRUCTURAL = frozenset({'elements', 'runtime_fields', 'memory', 'retrieval_registry',
    'generator', 'rng', 'abm', 'network', 'lifecycle', 'reflection', 'run_cursor',
    'events', 'summaries', 'indexes', 'embeddings', 'tracking_tool_box',
    'decision_points_report', 'ticks_report', 'steps_report', 'element_results',
    'phase_results', 'capture_events', 'accepted', 'docking_rows'})


class JsonCopyView:
    """Deferred, snapshot-only equivalent of existing JSON-copy normalization."""
    def __init__(self, value, *, generator=False):
        self.value, self.generator = value, generator


def json_copy_view(value, *, label=None, generator=False):
    return JsonCopyView(value, generator=generator)


class SequenceView:
    """Owner-thread iterator factory; never escapes the synchronous capture."""
    def __init__(self, factory, *, force_items=False):
        self.factory, self.force_items = factory, force_items
    def __iter__(self):
        return iter(self.factory())


class _Forced:
    def __init__(self,value):self.value=value


def _json_load(data):
    try:
        return json.loads(data, parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
    except (ValueError, TypeError, UnicodeError, RecursionError) as exc:
        raise CodecError(f'Invalid checkpoint node JSON: {exc}') from exc


def node_hash(kind, payload):
    return hashlib.sha256(_PREFIX + kind.encode('ascii') + b':' + payload).hexdigest()


def _small(value, budget=None):
    """Bounded look-ahead only; never copy an unbounded scientific container."""
    if budget is None: budget = [512, 48*1024]
    budget[0] -= 1
    if budget[0] < 0: return False
    if value is None or type(value) in (bool, int, float): return True
    if type(value) is str:
        budget[1] -= len(value)*4
        return budget[1] >= 0
    if type(value) in (list, tuple):
        return len(value) <= 16 and all(_small(v,budget) for v in value)
    if type(value) is dict:
        return len(value) <= 128 and all(_small(k,budget) and _small(v,budget) for k,v in value.items())
    return False


def _normalized_small(value, generator):
    if generator:
        from simulation_engine.sub_agents.generator_main import _to_jsonable
        value = _to_jsonable(value)
    return json.loads(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False))


class Staging:
    """Disk-backed TEMP rows and bounded immutable-byte LRU, one owner handle."""
    def __init__(self, connection, *, cache_bytes=CACHE_BYTES):
        self.conn, self.limit = connection, cache_bytes
        self.cache = OrderedDict()
        self.cache_size = 0
        self.conn.execute('PRAGMA temp_store=FILE')
        self.conn.execute('PRAGMA temp.cache_size=-2048')
        self.conn.execute('CREATE TEMP TABLE IF NOT EXISTS checkpoint_staging ('
                          'hash TEXT PRIMARY KEY, kind TEXT NOT NULL, payload BLOB NOT NULL, byte_count INTEGER NOT NULL)')

    def begin(self):
        self.conn.execute('DELETE FROM temp.checkpoint_staging')

    def abort(self):
        self.cache.clear(); self.cache_size = 0
        self.conn.execute('DELETE FROM temp.checkpoint_staging')

    def _remember(self, key, digest):
        size = sys.getsizeof(key[1])+sys.getsizeof(key)+sys.getsizeof(digest)+128
        if size > self.limit: return
        self.cache[key] = (digest,size)
        self.cache_size += size
        while self.cache_size > self.limit:
            _, (_,removed) = self.cache.popitem(last=False)
            self.cache_size -= removed

    def observed(self,key):
        hit=self.cache.get(key)
        if hit is not None:
            self.cache.move_to_end(key)
            return hit[0]
        return None

    def remember_observed(self,key,encoded,digest):
        # Charge the immutable comparison bytes as well as encoded bytes
        # and container/LRU overhead. No live scientific objects are retained.
        size=sys.getsizeof(encoded)+sys.getsizeof(key)+sys.getsizeof(key[2])+sys.getsizeof(digest)+256
        self.cache[key]=((encoded,digest),size)
        self.cache_size+=size
        while self.cache_size>self.limit:
            _,(_,removed)=self.cache.popitem(last=False)
            self.cache_size-=removed

    def put(self, kind, payload):
        if len(payload)>MAX_NODE_BYTES:
            raise CodecError('Checkpoint node exceeds the format byte limit')
        key = (kind,payload)
        hit = self.cache.get(key)
        if hit is not None:
            self.cache.move_to_end(key)
            return hit[0]
        digest = node_hash(kind,payload)
        row = self.conn.execute('SELECT kind, canonical_payload, byte_count FROM checkpoint_nodes WHERE hash=?',
                                (digest,)).fetchone()
        if row is not None:
            if row['kind'] != kind or bytes(row['canonical_payload']) != payload or row['byte_count'] != len(payload):
                raise StateIntegrityError('Existing checkpoint hash has conflicting content')
        else:
            self.conn.execute('INSERT OR IGNORE INTO temp.checkpoint_staging VALUES (?,?,?,?)',
                              (digest,kind,payload,len(payload)))
            if self.conn.execute('SELECT changes()').fetchone()[0] == 0:
                old = self.conn.execute('SELECT kind,payload FROM temp.checkpoint_staging WHERE hash=?',(digest,)).fetchone()
                if old['kind'] != kind or bytes(old['payload']) != payload:
                    raise StateIntegrityError('Staged checkpoint hash collision')
        self._remember(key,digest)
        return digest

    def publish(self, connection):
        nodes = total_bytes = 0
        for row in self.conn.execute('SELECT hash,kind,payload,byte_count FROM temp.checkpoint_staging'):
            connection.execute('INSERT OR IGNORE INTO checkpoint_nodes VALUES (?,?,?,?)',tuple(row))
            if connection.execute('SELECT changes()').fetchone()[0]:
                nodes += 1; total_bytes += row['byte_count']
            else:
                old = connection.execute('SELECT kind,canonical_payload,byte_count FROM checkpoint_nodes WHERE hash=?',
                                         (row['hash'],)).fetchone()
                if old['kind'] != row['kind'] or bytes(old['canonical_payload']) != bytes(row['payload']) or old['byte_count'] != row['byte_count']:
                    raise StateIntegrityError('Checkpoint node collision during commit')
        return nodes,total_bytes


class _Digest:
    def __init__(self):
        self.hash = hashlib.sha256(); self.buffer = bytearray()
    def write(self, data):
        self.buffer.extend(data)
        if len(self.buffer)>=MAX_NODE_BYTES:
            self.hash.update(self.buffer); self.buffer.clear()
    def finish(self):
        self.write(b'\n'); self.hash.update(self.buffer); self.buffer.clear()
        return self.hash.hexdigest()


class _References:
    def __init__(self,builder):
        self.builder=builder; self.levels=[[]]; self.count=0
    def append(self,digest):
        self.count+=1; self._append(0,digest)
    def _append(self,level,digest):
        while len(self.levels)<=level:self.levels.append([])
        page=self.levels[level]; page.append(digest)
        capacity=TAIL_REFS if level==0 else BRANCH_REFS
        if len(page)==capacity:
            ref=self.builder.meta('refs',{'level':level,'refs':page})
            self.levels[level]=[]
            self._append(level+1,ref)
    def finish(self):
        if not self.count:return None
        level=-1
        while level+1<len(self.levels):
            level+=1
            page=self.levels[level]
            if not page:continue
            ref=self.builder.meta('refs',{'level':level,'refs':page})
            if not any(self.levels[level+1:]):return ref
            self.levels[level]=[]
            self._append(level+1,ref)
        raise CodecError('Invalid reference tree')


class Builder:
    def __init__(self,staging, checkpoint_format=FORMAT):
        self.staging=staging; self.digest=_Digest(); self.depth=0
        if checkpoint_format not in (FORMAT, 'chunked_v2'): raise CodecError('Unknown checkpoint format')
        self.format=checkpoint_format; self.embedding_refs={}
    def embedding_reference(self,ref):
        from .embedding_artifacts import validate_ref
        validate_ref(ref)
        previous=self.embedding_refs.setdefault(ref['artifact_id'],ref)
        if previous != ref:raise CodecError('Conflicting embedding descriptors in checkpoint')
    def meta(self,kind,value):
        return self.staging.put(kind,canonical_json_bytes(value))
    def capture(self,payload):
        try:
            if self.format == 'chunked_v2' and 'elements' in payload:
                # Validate references while consuming each exported element,
                # once. Do not traverse arbitrary data or export the world a
                # second time. The wrapper changes neither order nor bytes.
                from .embedding_artifacts import element_references
                elements = payload['elements']
                if not isinstance(elements, (list, tuple, SequenceView)):
                    raise CodecError('Invalid snapshot elements')
                def checked_elements():
                    for element in elements:
                        for ref in element_references(element):
                            self.embedding_reference(ref)
                        yield element
                # Preserve tuple codec semantics for direct helper callers.
                if isinstance(elements, tuple):
                    checked = tuple(checked_elements())
                else:
                    checked = SequenceView(checked_elements,
                        force_items=isinstance(elements, SequenceView) and elements.force_items)
                payload = dict(payload, elements=checked)
            value=self.visit(payload,force=True)
            digest=self.digest.finish()
            root=self.meta('root',{'format':self.format,'codec':CODEC_SCHEMA_VERSION,
                                  'value':value,('descriptor_state_digest' if self.format == 'chunked_v2' else 'logical_state_digest'):digest})
            return root,digest
        except StateIntegrityError:raise
        except Exception as exc:
            raise CodecError(f'Checkpoint graph capture failed: {exc}') from exc

    def leaf(self,encoded):
        return self.leaf_bytes(canonical_json_bytes(encoded))

    def leaf_bytes(self,payload):
        if len(payload)>MAX_NODE_BYTES:raise CodecError('Oversized inline checkpoint value')
        self.digest.write(payload[:-1])
        return self.staging.put('value',payload)

    def observed_leaf(self,value,mode='typed'):
        if not _small(value):return None
        # C-level content observation of whitelisted builtin VALUES only.
        # This ephemeral key is never persisted or unpickled. Every capture
        # traverses the content anew; aliases may cause extra misses, never
        # false hits. The whitelist prevents invoking user __reduce__ hooks.
        key=('observed',mode,pickle.dumps(value,protocol=5))
        cached=self.staging.observed(key)
        if cached is not None:
            encoded,digest=cached
            self.digest.write(encoded[:-1])
            return digest
        normalized=_normalized_small(value,mode=='generator') if mode!='typed' else value
        encoded=canonical_json_bytes(encode_value(normalized))
        if len(encoded)>MAX_NODE_BYTES:return None
        self.digest.write(encoded[:-1])
        digest=self.staging.put('value',encoded)
        self.staging.remember_observed(key,encoded,digest)
        return digest

    def sequence(self,values,*,force_items=False):
        self.digest.write(b'['); refs=_References(self)
        for i,value in enumerate(values):
            if i:self.digest.write(b',')
            refs.append(self.visit(value,force=force_items))
        self.digest.write(b']')
        return self.meta('array',{'count':refs.count,'tree':refs.finish()})

    def object(self,fields):
        self.digest.write(b'{'); keys=[]; refs=[]
        for i,(key,value,force) in enumerate(sorted(fields,key=lambda p:p[0])):
            if i:self.digest.write(b',')
            self.digest.write(json.dumps(key,ensure_ascii=False).encode()+b':')
            keys.append(key); refs.append(self.visit(value,force=force))
        self.digest.write(b'}')
        return self.meta('object',{'keys':keys,'refs':refs})

    def mapping(self,items):
        # k is emitted before v by the canonical codec grammar. The iterator
        # factory is replayable and no mutable references survive this call.
        keys=SequenceView(lambda:(k for k,_ in items()))
        values=SequenceView(lambda:(_Forced(v) if k in _STRUCTURAL else v for k,v in items()))
        return self.object([('__t','dict',False),('k',keys,True),('v',values,True)])

    def visit(self,value,*,force=False):
        if self.depth>=200:raise CodecError('Checkpoint state exceeds nesting limit')
        self.depth+=1
        try:return self._visit(value,force)
        finally:self.depth-=1

    def _visit(self,value,force):
        if isinstance(value,_Forced):return self.visit(value.value,force=True)
        if isinstance(value,JsonCopyView):
            raw=value.value; generator=value.generator
            inline_sequence=not isinstance(raw,(list,tuple)) or all(v is None or isinstance(v,(str,bool,int,float)) for v in raw)
            if not force and inline_sequence:
                ref=self.observed_leaf(raw,'generator' if generator else 'json')
                if ref is not None:return ref
            if generator and is_dataclass(raw):raw=asdict(raw)
            # The original Memory JSON-copy normalizer serializes dict
            # instances only; other Mapping implementations (UserDict,
            # mapping proxies) are refused below as integrity stops. The
            # Generator normalizer keeps its broader Mapping support.
            if isinstance(raw,Mapping) and (generator or isinstance(raw,dict)):
                if generator:
                    # Existing _to_jsonable first stringifies keys (last wins).
                    keyed={str(k):v for k,v in raw.items()}
                    pairs=sorted(keyed.items())
                else:
                    pairs=[]
                    for k in sorted(raw):
                        key=next(iter(json.loads(json.dumps({k:None},allow_nan=False))))
                        pairs.append((key,raw[k]))
                return self.mapping(lambda:((k,JsonCopyView(v,generator=generator)) for k,v in pairs))
            if isinstance(raw,(list,tuple)) or (generator and isinstance(raw,set)):
                values=sorted(raw,key=str) if isinstance(raw,set) else raw
                return self.sequence(JsonCopyView(v,generator=generator) for v in values)
            if isinstance(raw,str):
                # JSON normalization leaves string content unchanged. Keep
                # large messages on the bounded fragment path too, rather
                # than trying to emit one oversized normalized value node.
                return self.visit(str.__str__(raw),force=True)
            return self.leaf(encode_value(_normalized_small(raw,generator)))

        if not force:
            # A sequence of records always gets record nodes and reference
            # pages, even while small. Scalar coordinates may remain inline.
            if not isinstance(value,(list,tuple)) or all(v is None or isinstance(v,(str,bool,int,float)) for v in value):
                ref=self.observed_leaf(value)
                if ref is not None:return ref
        if isinstance(value,SequenceView):return self.sequence(value,force_items=value.force_items)
        if isinstance(value,list):return self.sequence(value)
        if isinstance(value,dict):return self.mapping(lambda:value.items())
        if isinstance(value,tuple):
            return self.object([('__t','tuple',False),('v',SequenceView(lambda:iter(value)),True)])
        if isinstance(value,(set,frozenset)):
            return self.object([('__t','set' if isinstance(value,set) else 'frozenset',False),
                                ('v',SequenceView(lambda:iter(_stable_sorted(value))),True)])
        if isinstance(value,str):
            value=str.__str__(value)
            refs=_References(self); self.digest.write(b'"')
            for start in range(0,len(value),8192):
                fragment=json.dumps(value[start:start+8192],ensure_ascii=False)[1:-1].encode('utf8')
                self.digest.write(fragment);refs.append(self.staging.put('fragment',fragment))
            self.digest.write(b'"')
            return self.meta('string',{'count':refs.count,'tree':refs.finish()})
        import numpy as np
        if isinstance(value,np.ndarray):
            if type(value) not in (np.ndarray,np.matrix,np.ma.MaskedArray,np.memmap,type(np.ma.masked)):
                raise CodecError('Custom ndarray subclass has no streaming continuation contract')
            if value.dtype==object:
                if type(value) is np.matrix:
                    raise CodecError('Object matrix has no lossless codec restore contract')
                if isinstance(value,np.ma.MaskedArray):
                    mask=value.mask
                    def objects():
                        for index,item in enumerate(value.data.flat):
                            masked=bool(mask.flat[index]) if isinstance(mask,np.ndarray) else bool(mask)
                            yield None if masked else item
                    vals=SequenceView(objects)
                else:
                    # An inner masked ARRAY is a scientific object, not an
                    # outer masked POSITION. Recurse into it unchanged.
                    vals=SequenceView(lambda:iter(value.flat))
                fields=[('__t','ndarray_object',False),('s',list(value.shape),False),('v',vals,True)]
            else:
                def rows(prefix=(),dimension=0):
                    # Tuple indexing reduces matrix dimensions correctly.
                    # tolist(), rather than item(), preserves masked -> None
                    # normalization used by the original full codec.
                    if dimension==value.ndim:
                        item=value[prefix]
                        return item.tolist() if hasattr(item,'tolist') else item
                    return SequenceView(lambda:(rows(prefix+(i,),dimension+1)
                                               for i in range(value.shape[dimension])))
                fields=[('__t','ndarray',False),('d',value.dtype.str,False),
                        ('s',list(value.shape),False),('v',rows(),True)]
            return self.object(fields)
        # RNGs and scalar special types use the existing codec. This bounds
        # exceptional state to RNG-size, rather than creating a world envelope.
        encoded=encode_value(value)
        encoded_bytes=canonical_json_bytes(encoded)
        if len(encoded_bytes)<=MAX_NODE_BYTES:return self.leaf_bytes(encoded_bytes)
        raise CodecError(f'Unsupported oversized checkpoint scalar: {type(value).__name__}')


class Reader:
    """Cold verified graph reader; no trusted builder/cache state is required."""
    node_query = "SELECT kind,canonical_payload,byte_count FROM checkpoint_nodes WHERE hash=?"

    def __init__(self,connection, checkpoint_format=FORMAT):
        self.format=checkpoint_format
        self.conn=connection; self.active=set(); self.cache=OrderedDict(); self.cache_size=0
    def _valid_node_bytes(self, digest, kind, payload, byte_count):
        return (len(payload) <= MAX_NODE_BYTES and len(payload) == byte_count
                and node_hash(kind, payload) == digest)

    def node(self,digest,expected=None):
        if not isinstance(digest,str) or len(digest)!=64:
            raise CodecError('Invalid checkpoint node reference')
        cached=self.cache.get(digest)
        if cached is not None:
            self.cache.move_to_end(digest)
            kind,payload,_,_=cached
            if expected is not None and kind!=expected:raise CodecError('Checkpoint node kind mismatch')
            return kind,payload
        if _HASH.fullmatch(digest) is None:raise CodecError('Invalid checkpoint node reference')
        row=self.conn.execute(self.node_query,(digest,)).fetchone()
        if row is None:raise CodecError(f'Missing checkpoint node {digest}')
        kind=row['kind']; payload=row['canonical_payload']
        if not isinstance(payload, bytes):raise CodecError(f'Checkpoint node checksum mismatch: {digest}')
        if not self._valid_node_bytes(digest, kind, payload, row['byte_count']):
            raise CodecError(f'Checkpoint node checksum mismatch: {digest}')
        if expected is not None and kind!=expected:raise CodecError('Checkpoint node kind mismatch')
        size=len(payload)*64+4096
        self.cache[digest]=[kind,payload,_UNPARSED,size]; self.cache_size+=size
        while self.cache_size>CACHE_BYTES:
            _,(_,_,_,removed)=self.cache.popitem(last=False);self.cache_size-=removed
        return kind,payload
    def parsed(self,digest,expected=None):
        _,data=self.node(digest,expected)
        cached=self.cache.get(digest)
        if cached is not None and cached[2] is not _UNPARSED:return cached[2]
        value=_json_load(data)
        if cached is not None:cached[2]=value
        return value
    def refs(self,digest,expected_level=None,depth=0):
        if depth>32:raise CodecError('Checkpoint reference tree is too deep')
        value=self.parsed(digest,'refs')
        if not isinstance(value,dict) or set(value)!={'level','refs'}:raise CodecError('Invalid reference page')
        level=value['level']; refs=value['refs']
        if type(level) is not int or not 0<=level<=32 or (expected_level is not None and level!=expected_level):
            raise CodecError('Invalid reference page level')
        if not isinstance(refs,list) or not 1<=len(refs)<=(TAIL_REFS if level==0 else BRANCH_REFS):
            raise CodecError('Invalid reference page size')
        if level==0:yield from refs
        else:
            for child in refs:yield from self.refs(child,level-1,depth+1)
    def sequence_refs(self,value):
        if not isinstance(value,dict) or set(value)!={'count','tree'} or type(value['count']) is not int or value['count']<0:
            raise CodecError('Invalid checkpoint sequence')
        if value['count']==0:
            if value['tree'] is not None:raise CodecError('Empty sequence has a reference tree')
            return
        count=0
        for digest in self.refs(value['tree']):
            count+=1
            if count>value['count']:raise CodecError('Checkpoint sequence length mismatch')
            yield digest
        if count!=value['count']:raise CodecError('Truncated checkpoint sequence')
    def encoded(self,digest,depth=0):
        if depth>200 or digest in self.active:raise CodecError('Cyclic or over-deep checkpoint graph')
        self.active.add(digest)
        try:
            kind,data=self.node(digest)
            if kind=='value':return self.parsed(digest,'value')
            value=self.parsed(digest)
            if kind=='array':return [self.encoded(d,depth+1) for d in self.sequence_refs(value)]
            if kind=='string':
                pieces=[self.node(d,'fragment')[1] for d in self.sequence_refs(value)]
                result=_json_load(b'"'+b''.join(pieces)+b'"')
                if not isinstance(result,str):raise CodecError('Invalid string node')
                return result
            if kind=='object':
                if not isinstance(value,dict) or set(value)!={'keys','refs'}:raise CodecError('Invalid checkpoint object')
                keys,refs=value['keys'],value['refs']
                if not isinstance(keys,list) or not isinstance(refs,list) or len(keys)!=len(refs) or len(keys)>BRANCH_REFS:
                    raise CodecError('Invalid checkpoint object fields')
                if any(not isinstance(k,str) for k in keys) or keys!=sorted(set(keys)):
                    raise CodecError('Invalid checkpoint object key order')
                return {k:self.encoded(d,depth+1) for k,d in zip(keys,refs)}
            raise CodecError(f'Unexpected checkpoint node kind: {kind}')
        finally:self.active.remove(digest)
    def load_envelope(self,root):
        try:
            value=self.parsed(root,'root')
            digest_key = 'descriptor_state_digest' if self.format == 'chunked_v2' else 'logical_state_digest'
            if not isinstance(value,dict) or set(value)!={'format','codec','value',digest_key}:
                raise CodecError('Invalid checkpoint root shape')
            if value['format']!=self.format or value['codec']!=CODEC_SCHEMA_VERSION:
                raise CodecError('Unsupported checkpoint graph format')
            encoded=self.encoded(value['value'])
            if digest_value(encoded)!=value[digest_key]:
                raise CodecError('Checkpoint logical-state checksum mismatch')
            # Decode once here as a shape/type guard, before any live imports.
            self.decoded_payload = decode_value(encoded)
            return {'schema_version':CODEC_SCHEMA_VERSION,'payload':encoded,'digest':value[digest_key]}
        except StateIntegrityError:raise
        except Exception as exc:raise CodecError(f'Checkpoint graph restore failed: {exc}') from exc
