"""Durable pure embedding artifacts, shared by index rebuilds and queries.

Embedding caches use typed content/configuration identity because they are
pure vector artifacts, unlike actor decisions. Rebuilding an in-memory index
in a fresh worker therefore reuses its exact saved vectors and cannot shift
an actor's invocation ordinal. Credentials are read only at dispatch.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from simulation_engine.llm.prepared_transport import PreparedRequest, DispatchResult, canonical_payload_bytes
from .content_recovery import ContentStage
from .ledger import InvocationScope, invocation_scope
from .provider import NeedsAttentionError


class EmbeddingTransport:
    def __init__(self, encoder: Any, settings: Any, *, binary: bool = False) -> None:
        self.encoder, self.settings = encoder, settings
        self.result_kind = 'embedding_matrix_ref.v1' if binary else 'text'
        self.embedding_contract = {'parser_version':'embedding_parser.v1',
                                   'settings_fingerprint': settings.embedding_fingerprint()}
        from simulation_engine.sub_agents.pathway_retrieval import _OpenRouterEmbeddingEncoder
        self.remote = isinstance(encoder, _OpenRouterEmbeddingEncoder)

    def prepare(self, prompt, *, system_message='', request_kwargs=None):
        from simulation_engine.sub_agents.pathway_retrieval import OPENROUTER_EMBEDDING_ENDPOINT
        logical = json.loads(prompt)
        texts = logical['texts']
        payload = {'model': self.settings.model_name, 'input': texts, 'encoding_format': 'float'}
        if self.settings.truncate_dim:
            payload['dimensions'] = self.settings.truncate_dim
        endpoint = 'local://embedding'
        if self.remote:
            config = self.encoder._config()
            endpoint = str(config.get('embedding_base_url') or OPENROUTER_EMBEDDING_ENDPOINT).strip()
        return PreparedRequest('openrouter_embedding' if self.remote else 'local_embedding', endpoint,
                               payload, canonical_payload_bytes(payload), self.settings.model_name,
                               '', {}, self.settings.timeout_seconds, '', None)

    def dispatch(self, prepared):
        if self.remote:
            from simulation_engine.llm.prepared_transport import _post_exact_bytes
            config = self.encoder._config()
            key = str(config.get('apikey') or '').strip()
            if not key:
                raise NeedsAttentionError('config_error', 'OpenRouter embedding API key is not configured')
            headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
            if config.get('http_referer'): headers['HTTP-Referer'] = str(config['http_referer'])
            if config.get('x_title'): headers['X-Title'] = str(config['x_title'])
            return _post_exact_bytes(prepared.url, headers, prepared.payload_bytes, prepared.timeout,
                                     'OpenRouter embeddings')
        options = dict(batch_size=self.settings.batch_size, show_progress_bar=False,
                       convert_to_numpy=True, normalize_embeddings=self.settings.normalize_embeddings)
        if self.settings.truncate_dim: options['truncate_dim'] = self.settings.truncate_dim
        values = self.encoder.encode(prepared.payload['input'], **options)
        from simulation_engine.sub_agents.pathway_retrieval import _embedding_matrix
        vectors = _embedding_matrix(values, len(prepared.payload['input']))
        return DispatchResult({'data': [{'index': i, 'embedding': row.tolist()} for i, row in enumerate(vectors)]})

    def parse(self, prepared, data):
        from simulation_engine.sub_agents.pathway_retrieval import _embedding_matrix, _expected_width, _validate_response_model
        _validate_response_model(data, self.settings)
        rows = data.get('data')
        count = len(prepared.payload['input'])
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError('Embedding response has an invalid row count')
        ordered = [None] * count
        for row in rows:
            index = row.get('index') if isinstance(row, dict) else None
            if type(index) is not int or not 0 <= index < count or ordered[index] is not None:
                raise ValueError('Embedding response has invalid or duplicate indexes')
            ordered[index] = row.get('embedding')
        vectors = _embedding_matrix(ordered, count, _expected_width(self.settings))
        if self.result_kind == 'embedding_matrix_ref.v1':
            return {'matrix': vectors}
        return {'content': json.dumps(vectors.tolist(), allow_nan=False)}


def durable_encode(ledger: Any, encoder: Any, texts: list[str], settings: Any):
    from simulation_engine.sub_agents.pathway_retrieval import _embedding_matrix, _expected_width
    logical = json.dumps({'texts': texts, 'settings': settings.embedding_fingerprint()},
                         ensure_ascii=False, sort_keys=True)
    identity = hashlib.sha256(logical.encode()).hexdigest()
    binary = ledger.store.checkpoint_format == 'chunked_v2'
    transport = EmbeddingTransport(encoder, settings, binary=binary)
    def execute(prompt, *, _content_call_ordinal):
        return ledger._execute(role='embedding', transport=transport, prompt=prompt,
                               system_message='', request_kwargs={}, on_text_delta=None,
                               fixed_ordinal=_content_call_ordinal)

    execute.content_ledger, execute.content_role = ledger, 'embedding'
    with invocation_scope(InvocationScope(0, 0, 0, 'embedding_artifact', 'embedding', identity)):
        recovery = ContentStage(execute, 'embedding', identity, {'logical_sha256': identity})
        for _ in range(recovery.attempt_limit(3)):
            try:
                accepted = recovery.call(logical)
                if binary:
                    expected_width = _expected_width(settings)
                    if accepted.shape[0] != len(texts) or (expected_width and accepted.shape[1] != expected_width):
                        from .provider import StateIntegrityError
                        raise StateIntegrityError('Accepted embedding matrix dimensions mismatch')
                    vectors = accepted
                else:
                    vectors = _embedding_matrix(json.loads(accepted), len(texts), _expected_width(settings))
            except (ValueError, TypeError) as exc:
                last_error = str(exc)
                recovery.reject(exc)
            except Exception as exc:
                raise NeedsAttentionError('config_error', f'Embedding configuration/execution failed: {exc}') from exc
            else:
                recovery.accept({'rows': len(texts)})
                return vectors
        recovery.exhaust(f'Embedding repairs exhausted: {last_error}')
