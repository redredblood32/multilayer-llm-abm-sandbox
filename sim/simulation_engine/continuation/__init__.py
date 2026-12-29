"""Durable checkpoint/continuation subsystem for Simulation Engine.

Public surface:

- :class:`ContinuationStore` — SQLite (WAL + ``synchronous=FULL``) durable
  store: ledger, control, budgets, snapshots, verified backups, fencing.
- :class:`ContinuationController` — per-session binding to a processor.
- :class:`InvocationLedger` — durable wrapper for every LLM role callable.
- typed provider outcomes — :class:`ProviderSuspension`,
  :class:`NeedsAttentionError`, :class:`StateIntegrityError`.
- :mod:`preflight` — local storage-root policy.
"""

from __future__ import annotations

from .codecs import CodecError, decode_state, encode_state
from .controller import ContinuationController, code_fingerprint
from .ledger import InvocationLedger, InvocationScope, invocation_scope
from .preflight import (
    StoragePolicyError,
    prepare_storage_root,
    store_path_for_root,
    validate_storage_root,
)
from .provider import (
    NeedsAttentionError,
    ProviderSuspension,
    SimulationComplete,
    StateIntegrityError,
    TransportFailure,
    TransportRetryPolicy,
    UnsupportedRestoreContractError,
    classify_transport_failure,
)
from .store import (
    ContinuationStore,
    ContinuationStoreError,
    StaleEpochError,
    UnboundStoreHandleError,
    new_lineage_id,
)

__all__ = [
    "CodecError",
    "ContinuationController",
    "ContinuationStore",
    "ContinuationStoreError",
    "InvocationLedger",
    "InvocationScope",
    "NeedsAttentionError",
    "ProviderSuspension",
    "SimulationComplete",
    "StateIntegrityError",
    "StaleEpochError",
    "StoragePolicyError",
    "TransportFailure",
    "TransportRetryPolicy",
    "UnboundStoreHandleError",
    "UnsupportedRestoreContractError",
    "classify_transport_failure",
    "code_fingerprint",
    "decode_state",
    "encode_state",
    "invocation_scope",
    "new_lineage_id",
    "prepare_storage_root",
    "store_path_for_root",
    "validate_storage_root",
]
