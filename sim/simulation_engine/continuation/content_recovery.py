"""Semantic validation and explicitly granted, stage-local content recovery.

Provider parsing remains in the transport ledger. These append-only control
records describe the *consumer's* validation, without rewriting provider data.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
import hashlib
import json

from simulation_engine.shared.response_repair import POLICY_VERSION, repair_after_validation_failure

from .codecs import digest_value
from .ledger import current_scope, invocation_scope
from .provider import NeedsAttentionError, StateIntegrityError
from .store import invocation_id_for


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


class ContentStage:
    def __init__(self, llm, stage, key, payload):
        self.llm, self.stage, self.key = llm, stage, key
        self.ledger = getattr(llm, 'content_ledger', None)
        self.calls = 0
        self.previous_error = ''
        self.last_invocation_id = None
        self.local_repairs = []
        if self.ledger is None:
            return
        self.scope = current_scope()
        if self.scope is None:
            raise StateIntegrityError('Content stage requires an invocation scope')
        self.stage_id = 'content_' + _digest([self.ledger.lineage_id,
                                             self.scope.to_dict(), stage, key])
        rows = self.ledger.store.control_records()
        self.records = [row for row in rows if row['payload'].get('content_stage_id') == self.stage_id]
        opened = [r for r in self.records if r['kind'] == 'content_stage_open']
        base = {'content_stage_id': self.stage_id, 'stage': stage, 'task_key': key,
                'scope': self.scope.to_dict(), 'validator': stage + ':semantic.v1',
                'base_context_sha256': _digest(payload)}
        if opened:
            if opened[0]['payload'] != base:
                raise StateIntegrityError('Content stage frozen base context differs')
        else:
            self.ledger.store.record_control('content_stage_open', base)
        grants = [r['payload'] for r in self.records if r['kind'] == 'content_repair_grant']
        self.episode = grants[-1]['episode'] if grants else 0
        if grants:
            self.previous_error = grants[-1]['previous_error']
        self.call_scope = replace(self.scope, ancestry=self.scope.ancestry +
                                  (f'{self.stage_id}:recovery:{self.episode}',))

    def attempt_limit(self, default):
        return 3 if self.ledger is not None and self.episode > 0 else default

    def call(self, payload):
        self.calls += 1
        if self.ledger is None:
            return self.llm(payload)
        self.last_invocation_id = invocation_id_for(
            lineage_id=self.ledger.lineage_id, dp=self.call_scope.dp,
            tick=self.call_scope.tick, step_index=self.call_scope.step_index,
            step_id=self.call_scope.step_id, element_type=self.call_scope.element_type,
            element_id=self.call_scope.element_id, role=self.llm.content_role,
            call_ordinal=self.calls, ancestry=self.call_scope.ancestry)
        with invocation_scope(self.call_scope):
            return self.llm(payload, _content_call_ordinal=self.calls)

    def _record_once(self, kind, payload, identity):
        existing = [r['payload'] for r in self.ledger.store.control_records(kind)
                    if all(r['payload'].get(k) == v for k, v in identity.items())]
        if existing:
            # Replay must reach the same verdict; error wording may differ.
            if any(existing[-1].get(k) != payload.get(k) for k in ('status', 'normalized_digest')):
                raise StateIntegrityError('Content validation changed during replay')
            return
        self.ledger.store.record_control(kind, payload)

    def _validation(self, status, *, error=None, normalized=None):
        if self.ledger is None:
            return
        invocation = self.last_invocation_id
        payload = {'content_stage_id': self.stage_id, 'stage': self.stage,
                   'task_key': self.key, 'validator': self.stage + ':semantic.v1',
                   'episode': self.episode, 'attempt': self.calls,
                   'invocation_id': invocation,
                   'request_id': self.ledger.store.latest_request_id(invocation) if invocation else None,
                   'status': status, 'error': str(error)[:2000] if error is not None else None,
                   'normalized_digest': digest_value(normalized) if status == 'valid' else None}
        self._record_once('content_validation', payload,
                          {'content_stage_id': self.stage_id, 'episode': self.episode,
                           'attempt': self.calls})

    def repair(self, raw, error, *, parse, validate, policy, acceptance_check=None):
        """One local pass after a failed validation; returns normalized or raises.

        The attempt's single verdict stays with the caller, so nothing is
        rejected here. A response that cannot be parsed keeps its original error.
        Run any existing final acceptance check before finalising repair diagnostics.
        """
        try:
            parsed = parse(raw)
        except Exception:
            raise error
        if not isinstance(parsed, Mapping):
            raise error
        outcome = repair_after_validation_failure(
            parsed, initial_error=error, policy=policy, validate=validate)
        if outcome.valid and acceptance_check is not None:
            try:
                acceptance_check(outcome.normalized)
            except Exception as exc:
                outcome = replace(outcome, normalized=None, error=exc)
        if outcome.corrections:
            self._record_repair(policy, error, outcome)
        if outcome.valid:
            return outcome.normalized
        raise outcome.error

    def _record_repair(self, policy, error, outcome):
        accepted = outcome.valid
        record = {'policy': policy.name, 'policy_version': POLICY_VERSION,
                  'attempt': self.calls, 'initial_error': str(error)[:2000],
                  'corrections': list(outcome.corrections),
                  'status': 'accepted' if accepted else 'rejected',
                  'final_error': None if accepted else str(outcome.error)[:2000],
                  'normalized_digest': digest_value(outcome.normalized) if accepted else None}
        self.local_repairs.append(record)
        if self.ledger is None:
            return
        invocation = self.last_invocation_id
        payload = {**record, 'content_stage_id': self.stage_id, 'stage': self.stage,
                   'task_key': self.key, 'episode': self.episode, 'invocation_id': invocation,
                   'request_id': self.ledger.store.latest_request_id(invocation) if invocation else None}
        # Identity covers the edits and result; error wording may differ on replay.
        payload['repair_id'] = 'repair_' + _digest(
            [self.stage_id, self.episode, self.calls, POLICY_VERSION, record['corrections'],
             record['status'], record['normalized_digest']])
        existing = [r['payload'] for r in self.ledger.store.control_records('content_local_repair')
                    if r['payload'].get('content_stage_id') == self.stage_id
                    and r['payload'].get('episode') == self.episode
                    and r['payload'].get('attempt') == self.calls
                    and r['payload'].get('policy_version') == POLICY_VERSION]
        if existing:
            if existing[-1]['repair_id'] != payload['repair_id']:
                raise StateIntegrityError('Local response repair changed during replay')
            return
        self.ledger.store.record_control('content_local_repair', payload)

    def reject(self, error):
        self._validation('invalid', error=error)

    def accept(self, normalized):
        self._validation('valid', normalized=normalized)

    def exhaust(self, error):
        if self.ledger is None:
            return
        journaled = [r['payload'] for r in self.ledger.store.control_records('content_exhausted')
                     if r['payload'].get('content_stage_id') == self.stage_id
                     and r['payload'].get('episode') == self.episode]
        if journaled:
            # A replayed exhaustion keeps the recorded failure's grant identity.
            raise NeedsAttentionError('content_repair', journaled[-1]['error'], journaled[-1])
        payload = {'content_stage_id': self.stage_id, 'stage': self.stage,
                   'task_key': self.key, 'episode': self.episode,
                   'invocation_id': self.last_invocation_id,
                   'request_id': self.ledger.store.latest_request_id(self.last_invocation_id),
                   'validator': self.stage + ':semantic.v1', 'error': str(error)[:2000],
                   'attempts': self.calls}
        payload['failure_id'] = 'failure_' + _digest(payload)
        self.ledger.store.record_control('content_exhausted', payload)
        raise NeedsAttentionError('content_repair', str(error), payload)


def grant_content_repair(store, detail, *, actor):
    """One atomic three-attempt grant per recorded failure; caller owns run lock."""
    failure_id = detail.get('failure_id')
    if not failure_id or not detail.get('content_stage_id'):
        raise StateIntegrityError('Content failure lacks a recoverable stage identity')
    records = store.control_records()
    failures = [r['payload'] for r in records if r['kind'] == 'content_exhausted'
                and r['payload'].get('failure_id') == failure_id]
    if not failures or failures[-1] != detail:
        raise StateIntegrityError('Content failure provenance does not match journal')
    grants = [r['payload'] for r in records if r['kind'] == 'content_repair_grant'
              and r['payload'].get('content_stage_id') == detail['content_stage_id']]
    if any(g['failure_id'] == failure_id for g in grants):
        return False
    current_episode = grants[-1]['episode'] if grants else 0
    if detail['episode'] != current_episode:
        raise StateIntegrityError('Content repair grant targets a stale failure')
    if any(r['kind'] == 'content_validation' and
           r['payload'].get('content_stage_id') == detail['content_stage_id'] and
           r['payload'].get('episode') == current_episode and
           r['payload'].get('status') == 'valid' for r in records):
        raise StateIntegrityError('Validated content stage cannot receive a repair grant')
    store.record_control('content_repair_grant', {
        'content_stage_id': detail['content_stage_id'], 'failure_id': failure_id,
        'episode': current_episode + 1, 'previous_error': detail['error'],
        'max_attempts': 3, 'actor': actor,
        'supersedes_invocation_id': detail['invocation_id'],
        'supersedes_request_id': detail['request_id']}, admin=True)
    return True
