"""Streamlit-free Pathway durable execution machinery.

This module is mechanically extracted from the established Pathway phase
machine.  UI ownership is supplied by the boundary functions defined below.
"""
from __future__ import annotations
import pandas as pd
import asyncio
import copy
import os
import shutil
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
import networkx as nx
import json
import threading
from pathlib import Path
from itertools import combinations
from math import ceil, comb
from datetime import datetime
from typing import Any, Callable, Mapping
from shared_json_io import atomic_write_json, atomic_write_json_gzip, load_json
from pre_simulation.pathway_builder.llm.llm_router_memory_pathway import LLMrouter
from pre_simulation.pathway_builder.llm.llm_model_capabilities_memory_pathway import ASYNC_PROVIDERS
from pre_simulation.shared.contracts.end_to_end_contract import agent_grounding_memory_pathway_path
from pre_simulation.shared.contracts.agent_grounding_contract import build_agent_grounding_manifest, normalize_agent_grounding_manifest, write_agent_grounding_manifest
from pre_simulation.shared.contracts.profile_variable_contract import canonical_profile_variables, normalize_variable_names, project_profile_values, validate_canonical_pathways, validate_selected_groups
from pre_simulation.pathway_builder.algorithms.algo_1_optimise_sample import optimise_sample_for_depth
from pre_simulation.pathway_builder.algorithms.algo_2_redundancy import AUDIT_INPUT_CONTRACT_VERSION, CLASSIFIER_CONTRACT_VERSION, CLASSIFIER_SET_MAX_ITEMS, COMPATIBLE_CLASSIFIER_CONTRACT_VERSIONS, DEFAULT_BI_ENCODER_MODEL, DEFAULT_LOCAL_BI_ENCODER_BATCH_SIZE, DEFAULT_OPENROUTER_BI_ENCODER_BATCH_SIZE, DEFAULT_STS_MODEL, RedundancySettings, aggregate_depth_metrics, aggregate_flat_metrics, build_bounded_classifier_sets, classifier_set_manifest_metrics, decide_depth_permission, evaluate_depth_redundancy, evaluate_depth_redundancy_full_audit_cohort, finalize_flat_full_audit_batches, flat_full_audit_manifest, flat_full_audit_score_compatibility, flatten_pathway_items, make_semantic_scorer, pair_scores_from_dicts, pair_scores_to_dicts, records_from_dicts, records_to_dicts, restore_flat_classifier_set_scores, score_flat_full_audit_batch, FlatRedundancyResult
from pre_simulation.pathway_builder.algorithms.algo_2_redundancy import validate_calibration_result
from pre_simulation.pathway_builder.algorithms.depth_stopping import LEGACY_DEPTH_STOP_RULE, NOVELTY_DEPTH_STOP_RULE, CalibrationReviewError, calibration_stop_explanation
from pre_simulation.pathway_builder.algorithms.calibration_profiles import CalibrationSettings, select_calibration_profiles
from pre_simulation.pathway_builder.algorithms.algo_2_llm_adjudicator import LLMRedundancyAdjudicator
from pre_simulation.pathway_builder.llm.llm_model_capabilities_memory_pathway import validate_resume_max_tokens
from pre_simulation.pathway_builder.retrieval.openrouter_embeddings import LOCAL_EMBEDDING_PROVIDER, OPENROUTER_EMBEDDING_PROVIDER, OPENROUTER_OPENAI_EMBEDDING_MODEL, normalise_embedding_provider, normalise_openrouter_model, read_openrouter_config, validate_saved_dimensions
from pre_simulation.pathway_builder.checkpoints.models import AtomicTextFile, ArtifactReference, ProjectStatus
from pre_simulation.pathway_builder.checkpoints.runtime import ArtifactWrite, MemoryPathwayRunRepository, build_chat_profile_artifact_writes
from pre_simulation.pathway_builder.orchestration.pathway_order_scheduler import (
    PATHWAY_ORDER_EXECUTION_CONTRACT_VERSION,
    PathwayOrderBatchStore,
    PathwayOrderError,
    aggregate_pathway_order_batch,
    batch_canonical_ready,
)
from pre_simulation.shared.project_manager import ArtifactInput, PreSimulationProjectStore
from pre_simulation.pathway_builder.orchestration.memory_pathway_backened import (
    DEFAULT_PATHWAY_COMBINATION_BATCH_SIZE,
    PATHWAY_TEXT_MERGE_TOKEN_CAP,
    PathwayBuilderAgent,
    agent,
    build_pathway_agent_request,
    execute_pathway_agent_pack,
    execute_pathway_agent_pack_async,
    pack_pathway_agent_requests,
    pathway_tokenizer_metadata,
)
MEMORY_PATHWAY_BUNDLE_SCHEMA_VERSION = 'memory_pathway_bundle.v1'
DETAILED_PATHWAY_COLUMNS = ['id', 'element_id', 'agent_type', 'vars_and_values', 'pathways']
SIMULATION_READY_COLUMNS = ['profile_id', 'element_id', 'agent_type', 'profile_var_value', 'profile']
DEPTH_PERMISSION_EXPLANATIONS = {'depth2_bootstrap': 'Continuing after the required baseline depth.', 'algorithm_2_continue': 'Continuing because the cumulative low-gain allowance is not exhausted.', 'algorithm_2_stop': 'Stopped after exhausting the cumulative low-gain allowance.', 'max_depth_ceiling_reached': 'Stopped at the configured maximum pathway depth.'}
CLASSIFIER_CONFIRMATION_REQUEST_THRESHOLD = 100
LLM_TASK_LABELS_MEMORY_PATHWAY = {
    'pathway_builder': 'Pathway Builder',
    'redundancy_adjudicator': 'Redundancy Adjudicator',
    'planner': 'Planner Agent',
    'decomposition': 'Decomposition Agent',
    'chat': 'Chat',
}

def _depth_permission_explanation(reason, *, fallback='In progress'):
    """Return user-facing calibration text without exposing reason codes."""
    clean_reason = str(reason or '').strip()
    if not clean_reason:
        return fallback
    return DEPTH_PERMISSION_EXPLANATIONS.get(clean_reason, fallback)

def _clamp_int(value, minimum, maximum):
    """Clamp an integer-like value into inclusive bounds."""
    minimum = int(minimum)
    maximum = max(minimum, int(maximum))
    try:
        clean_value = int(value)
    except (TypeError, ValueError):
        clean_value = minimum
    return min(max(clean_value, minimum), maximum)
def _profile_var_value_payload(profile, variable_names):
    """Return only the canonical var:value payload used for pathway inference."""
    return project_profile_values(profile, variable_names)

def _selection_result_to_payload(result):
    """Return a session-state friendly Algorithm 1 result summary."""
    return {'depth': int(result.depth), 'budget': int(result.budget), 'candidate_count': int(result.candidate_count), 'selected_groups': [list(group) for group in result.selected_groups], 'average_overlap': float(result.average_overlap), 'selected_count': int(result.selected_count), 'removed_count': int(result.removed_count), 'survival_rate': float(result.survival_rate), 'removal_rate': float(result.removal_rate), 'initial_average_overlap': float(result.initial_average_overlap), 'final_average_overlap': float(result.final_average_overlap), 'overlap_reduction': float(result.initial_average_overlap) - float(result.final_average_overlap), 'accepted_swap_count': int(result.accepted_swap_count), 'iteration_trace': list(result.iteration_trace or []), 'contract_version': result.contract_version, 'objective_version': result.objective_version, 'schema_fingerprint': result.schema_fingerprint, 'mode': result.mode, 'selected_ranks': list(result.selected_ranks), 'variable_frequencies': dict(result.variable_frequencies), 'initial_overlap_units': int(result.initial_overlap_units), 'overlap_units': int(result.overlap_units), 'lower_bound_units': int(result.lower_bound_units), 'optimality_gap_units': int(result.optimality_gap_units), 'construction_restarts': int(result.construction_restarts), 'duplicate_repair_count': int(result.duplicate_repair_count), 'stop_reason': result.stop_reason}

def pathway_order_execution_contract(controller):
    """Return the internal sampler/generation proof for parent publication."""
    contract = {
        'schema_version': PATHWAY_ORDER_EXECUTION_CONTRACT_VERSION,
        'schema_fingerprint': str(controller.get('sampler_schema_fingerprint') or ''),
        'variable_names': list(controller.get('sampler_variable_names') or []),
        'calibrated_depth': int(controller.get('calibrated_depth') or 0),
        'selected_groups_by_depth': _jsonable_payload(
            controller.get('selected_groups_by_depth') or {}
        ),
        'sampler_results_by_depth': _jsonable_payload(
            controller.get('sampler_results_by_depth') or {}
        ),
        'generation_coverage_by_depth': _jsonable_payload(
            controller.get('generation_coverage_by_depth') or {}
        ),
    }
    settings = _normalise_algo2_settings(controller.get('algo2_settings'))
    if settings.bi_encoder_effective_dimensions is not None:
        contract['bi_encoder_effective_dimensions'] = settings.bi_encoder_effective_dimensions
    return contract

def _optimise_depth_sample_payload(variable_names, depth, sample_budget, schema_fingerprint=None):
    """Run Algorithm 1 for one depth and return selected groups plus diagnostics."""
    result = optimise_sample_for_depth(variable_names, int(depth), int(sample_budget), schema_fingerprint=schema_fingerprint)
    return ([tuple(group) for group in result.selected_groups], _selection_result_to_payload(result))

def _normalise_algo2_settings(settings=None):
    """Return Algorithm 2 settings from a dict/dataclass/control payload."""
    if isinstance(settings, RedundancySettings):
        comparison_mode = 'aggressive_pruning' if str(settings.comparison_mode or '').strip().lower() == 'aggressive_pruning' else 'full_audit'
        bi_encoder_provider = normalise_embedding_provider(getattr(settings, 'bi_encoder_provider', LOCAL_EMBEDDING_PROVIDER))
        bi_encoder_model_name = normalise_openrouter_model(settings.bi_encoder_model_name) if bi_encoder_provider == OPENROUTER_EMBEDDING_PROVIDER else str(settings.bi_encoder_model_name or DEFAULT_BI_ENCODER_MODEL)
        if settings.comparison_mode == comparison_mode and settings.bi_encoder_provider == bi_encoder_provider and (settings.bi_encoder_model_name == bi_encoder_model_name):
            return settings
        return replace(settings, comparison_mode=comparison_mode, bi_encoder_provider=bi_encoder_provider, bi_encoder_model_name=bi_encoder_model_name)
    payload = dict(settings or {})

    def payload_float(key, default):
        value = payload.get(key, default)
        if value is None or value == '':
            return float(default)
        try:
            return float(value)
        except (TypeError, ValueError):
            return float(default)
    payload_bi_encoder_provider = normalise_embedding_provider(payload.get('bi_encoder_provider', LOCAL_EMBEDDING_PROVIDER))
    payload_bi_encoder_batch_default = DEFAULT_OPENROUTER_BI_ENCODER_BATCH_SIZE if payload_bi_encoder_provider == OPENROUTER_EMBEDDING_PROVIDER else DEFAULT_LOCAL_BI_ENCODER_BATCH_SIZE
    settings = RedundancySettings(max_reasonings_per_group=int(payload.get('max_reasonings_per_group', 1) or 1), analyze_within_group=bool(payload.get('analyze_within_group', False)), theta_mu=payload_float('theta_mu', 0.7), theta_mu_upper=payload_float('theta_mu_upper', 0.9), theta_x=payload_float('theta_x', 0.55), theta_k=payload_float('theta_k', 0.35), theta_delta=payload_float('theta_delta', 0.05), depth_patience=payload.get('depth_patience', 1) if payload.get('depth_stop_rule') == NOVELTY_DEPTH_STOP_RULE else int(payload.get('depth_patience', 1) or 1), depth_stop_rule=payload.get('depth_stop_rule', LEGACY_DEPTH_STOP_RULE), novelty_yield_threshold=payload.get('novelty_yield_threshold', 0.30), batch_size=64, lambda_degree=float(payload.get('lambda_degree', 0.0) or 0.0), comparison_mode='aggressive_pruning' if str(payload.get('comparison_mode', '') or '').strip().lower() == 'aggressive_pruning' else 'full_audit', sts_model_name=DEFAULT_STS_MODEL, device=str(payload.get('device', 'auto')), encoder_backend=str(payload.get('encoder_backend', 'bi_encoder')), use_sts=False, bi_encoder_provider=payload_bi_encoder_provider, bi_encoder_parallel_requests=payload.get('bi_encoder_parallel_requests'), bi_encoder_model_name=normalise_openrouter_model(payload.get('bi_encoder_model_name')) if payload_bi_encoder_provider == OPENROUTER_EMBEDDING_PROVIDER else str(payload.get('bi_encoder_model_name', DEFAULT_BI_ENCODER_MODEL) or DEFAULT_BI_ENCODER_MODEL), bi_encoder_threshold=0.30, bi_encoder_batch_size=int(payload.get('bi_encoder_batch_size', payload_bi_encoder_batch_default) or payload_bi_encoder_batch_default), bi_encoder_normalize_embeddings=bool(payload.get('bi_encoder_normalize_embeddings', True)), bi_encoder_truncate_dim=int(payload.get('bi_encoder_truncate_dim', 0) or 0), bi_encoder_prompt_name=str(payload.get('bi_encoder_prompt_name', '') or ''), bi_encoder_prompt=str(payload.get('bi_encoder_prompt', '') or ''), bi_encoder_attention=str(payload.get('bi_encoder_attention', 'default') or 'default'), population_qwen_only=payload.get('population_qwen_only', False), use_llm_adjudicator=bool(payload.get('use_llm_adjudicator', True)), llm_prompt_batch_size=int(payload.get('llm_prompt_batch_size', 40) or 40), llm_adjudicator_fail_policy=str(payload.get('llm_adjudicator_fail_policy', 'include') or 'include'))
    validate_saved_dimensions(payload, 'bi_encoder_effective_dimensions', settings.bi_encoder_effective_dimensions)
    return settings

def _algo2_settings_to_payload(settings):
    """Return a JSON-friendly settings payload for controller state."""
    settings = _normalise_algo2_settings(settings)
    payload = {'max_reasonings_per_group': int(settings.max_reasonings_per_group), 'analyze_within_group': bool(settings.analyze_within_group), 'theta_mu': float(settings.theta_mu), 'theta_mu_upper': float(settings.theta_mu_upper), 'theta_x': float(settings.theta_x), 'theta_k': float(settings.theta_k), 'theta_delta': float(settings.theta_delta), 'depth_patience': int(settings.depth_patience), 'depth_stop_rule': settings.depth_stop_rule, 'novelty_yield_threshold': float(settings.novelty_yield_threshold), 'batch_size': int(settings.batch_size), 'lambda_degree': float(settings.lambda_degree), 'comparison_mode': settings.comparison_mode, 'sts_model_name': settings.sts_model_name, 'device': settings.device, 'encoder_backend': settings.encoder_backend, 'use_sts': bool(settings.use_sts), 'bi_encoder_provider': settings.bi_encoder_provider, 'bi_encoder_model_name': settings.bi_encoder_model_name, 'bi_encoder_threshold': float(settings.bi_encoder_threshold), 'bi_encoder_batch_size': int(settings.bi_encoder_batch_size), 'bi_encoder_parallel_requests': settings.bi_encoder_parallel_requests, 'bi_encoder_normalize_embeddings': bool(settings.bi_encoder_normalize_embeddings), 'bi_encoder_truncate_dim': int(settings.bi_encoder_truncate_dim), 'bi_encoder_prompt_name': settings.bi_encoder_prompt_name, 'bi_encoder_prompt': settings.bi_encoder_prompt, 'bi_encoder_attention': settings.bi_encoder_attention, 'population_qwen_only': settings.population_qwen_only, 'use_llm_adjudicator': bool(settings.use_llm_adjudicator), 'llm_prompt_batch_size': int(settings.llm_prompt_batch_size), 'llm_adjudicator_fail_policy': settings.llm_adjudicator_fail_policy}
    if settings.bi_encoder_effective_dimensions is not None:
        payload['bi_encoder_effective_dimensions'] = settings.bi_encoder_effective_dimensions
    return payload

def _get_algo2_scorer(settings):
    """Return the Algorithm 2 scorer for this runtime."""
    return make_semantic_scorer(_normalise_algo2_settings(settings), openrouter_config_provider=read_openrouter_config)

def _normalise_sampler_results_by_depth(results_by_depth):
    """Return sampler result payloads keyed by int depth."""
    normalized = {}
    for depth, payload in (results_by_depth or {}).items():
        try:
            depth_int = int(depth)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict):
            normalized[depth_int] = payload
    return dict(sorted(normalized.items()))

def _build_sampler_survival_dataframe(results_by_depth):
    """Build the survival/removal dashboard dataframe."""
    rows = []
    for depth, result in _normalise_sampler_results_by_depth(results_by_depth).items():
        rows.append({'depth': depth, 'candidate_count': int(result.get('candidate_count', 0) or 0), 'selected_count': int(result.get('selected_count', 0) or 0), 'removed_count': int(result.get('removed_count', 0) or 0), 'survival_rate': float(result.get('survival_rate', 0.0) or 0.0), 'removal_rate': float(result.get('removal_rate', 0.0) or 0.0), 'budget': int(result.get('budget', 0) or 0)})
    return pd.DataFrame(rows)

def _build_sampler_trace_dataframe(results_by_depth):
    """Build the optimisation trace dashboard dataframe."""
    rows = []
    for depth, result in _normalise_sampler_results_by_depth(results_by_depth).items():
        for trace in result.get('iteration_trace', []) or []:
            if not isinstance(trace, dict):
                continue
            rows.append({'depth': depth, 'iteration': int(trace.get('iteration', 0) or 0), 'average_overlap': float(trace.get('average_overlap', 0.0) or 0.0), 'accepted_swap': bool(trace.get('accepted_swap', False)), 'delta': float(trace.get('delta', 0.0) or 0.0), 'event': str(trace.get('event', ''))})
    return pd.DataFrame(rows)

def _normalise_algo2_results_by_depth(results_by_depth):
    """Return Algorithm 2 result payloads keyed by int depth."""
    normalized = {}
    for depth, payload in (results_by_depth or {}).items():
        try:
            depth_int = int(depth)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict):
            normalized[depth_int] = payload
    return dict(sorted(normalized.items()))

def _build_algo2_summary_dataframe(results_by_depth):
    """Build the Algorithm 2 depth summary dataframe."""
    rows = []
    for depth, payload in _normalise_algo2_results_by_depth(results_by_depth).items():
        metrics = payload.get('metrics', {}) if isinstance(payload, dict) else {}
        rows.append({'depth': depth, 'raw_count': int(metrics.get('raw_count', 0) or 0), 'retained_count': int(metrics.get('retained_count', 0) or 0), 'removed_count': int(metrics.get('removed_count', 0) or 0), 'same_group_removed': int(metrics.get('same_group_removed', 0) or 0), 'cross_depth_removed': int(metrics.get('cross_depth_removed', 0) or 0), 'same_depth_removed': int(metrics.get('same_depth_removed', 0) or 0), 'xred': float(metrics.get('xred', 0.0) or 0.0), 'k_rate': float(metrics.get('k_rate', 0.0) or 0.0), 'efficiency': float(metrics.get('efficiency', 0.0) or 0.0), 'delta_efficiency': float(metrics.get('delta_efficiency', 0.0) or 0.0), 'max_similarity_score': float(metrics.get('max_similarity_score', 0.0) or 0.0), 'max_sts_similarity': float(metrics.get('max_sts_similarity', 0.0) or 0.0), 'max_cross_depth_score': float(metrics.get('max_cross_depth_score', 0.0) or 0.0), 'red_rate_same_group': float(metrics.get('red_rate_same_group', 0.0) or 0.0), 'red_rate_cross_depth': float(metrics.get('red_rate_cross_depth', 0.0) or 0.0), 'red_rate_same_depth': float(metrics.get('red_rate_same_depth', 0.0) or 0.0)})
    return pd.DataFrame(rows)

def _format_audit_record(record, fallback_depth=None, fallback_group=None, fallback_id='', fallback_text=''):
    """Return compact visible text for one Algorithm 2 record."""
    record = record if isinstance(record, dict) else {}
    depth = record.get('depth', fallback_depth)
    group = record.get('group', fallback_group or [])
    if isinstance(group, str):
        group_text = group
    else:
        group_text = ', '.join((str(value) for value in group or []))
    reasoning = str(record.get('mechanism', record.get('reasoning', '')) or '').strip()
    if not reasoning:
        reasoning = str(fallback_text or '').strip()
    if not reasoning:
        reasoning = str(fallback_id or record.get('record_id', '') or '').strip()
    return f'd{depth} [{group_text}] :: {reasoning}'

def _build_agent_record_maps(results_by_depth):
    """Return global record and final-decision maps keyed by agent id."""
    record_maps = {}
    decision_maps = {}
    for _depth, payload in _normalise_algo2_results_by_depth(results_by_depth).items():
        for agent_payload in payload.get('agents', []) or []:
            if not isinstance(agent_payload, dict):
                continue
            agent_id = str(agent_payload.get('agent_id', ''))
            record_by_id = record_maps.setdefault(agent_id, {})
            decision_by_id = decision_maps.setdefault(agent_id, {})
            for record in (agent_payload or {}).get('raw_records', []) or []:
                if not isinstance(record, dict):
                    continue
                record_id = str(record.get('record_id', '')).strip()
                if record_id:
                    record_by_id[record_id] = record
                    decision_by_id.setdefault(record_id, 'included')
            for record in (agent_payload or {}).get('retained_records', []) or []:
                if not isinstance(record, dict):
                    continue
                record_id = str(record.get('record_id', '')).strip()
                if record_id:
                    record_by_id[record_id] = record
                    decision_by_id[record_id] = 'included'
            for record in (agent_payload or {}).get('removed_records', []) or []:
                if not isinstance(record, dict):
                    continue
                record_id = str(record.get('record_id', '')).strip()
                if not record_id:
                    continue
                removal_stage = str(record.get('removal_stage', '') or '').strip()
                if not removal_stage or removal_stage == 'kept':
                    removal_stage = 'removed'
                record_by_id[record_id] = record
                decision_by_id[record_id] = f'excluded:{removal_stage}'
    return (record_maps, decision_maps)

def _sts_gate_decision(score, settings):
    """Return the compact visible STS gate decision for one pair score."""
    settings = _normalise_algo2_settings(settings)
    comparison_status = str(score.get('comparison_status', 'evaluated') or 'evaluated')
    if comparison_status == 'pruned_after_removal':
        return 'not_run:pruned_after_removal'
    if comparison_status.startswith('inferred_'):
        return f'not_run:{comparison_status}'
    if not bool(score.get('sts_evaluated', True)):
        source = str(score.get('similarity_source', '') or '')
        if source == 'bi_encoder':
            return 'not_run:sts_disabled'
        if source == 'lexical_fallback':
            return 'not_run:lexical_fallback'
        return 'not_run:bi_encoder_gate'
    decision_score = float(score.get('similarity_score', score.get('sts_similarity', 0.0)) or 0.0)
    if decision_score < float(settings.theta_mu):
        return 'below_threshold:keep'
    if bool(score.get('llm_adjudicated', False)) or str(score.get('llm_decision', '') or '').strip() or str(score.get('classifier_request_id', '') or '').strip() or (int(score.get('classifier_batch_index', 0) or 0) > 0):
        return 'classifier_band:stored_execution'
    if bool(settings.use_llm_adjudicator) and decision_score > float(settings.theta_mu_upper):
        return 'above_upper:auto_exclude'
    if bool(settings.use_llm_adjudicator):
        return 'classifier_band:review'
    return 'above_threshold:redundant_without_llm'

def _llm_review_decision(score, settings):
    """Return the compact visible LLM review decision for one pair score."""
    _normalise_algo2_settings(settings)
    if str(score.get('llm_error', '') or '').strip():
        return 'error:keep'
    if not bool(score.get('llm_adjudicated', False)):
        return 'not_sent'
    decision = str(score.get('llm_decision', '') or '').strip().lower()
    if decision in {'include', 'exclude'}:
        return decision
    return 'not_sent'

def _bi_encoder_gate_decision(score):
    """Return the visible bi-encoder gate decision for one pair score."""
    decision = str(score.get('bi_encoder_gate_decision', '') or '').strip()
    return decision or 'not_run'

def _pathway_outcome(record_id, decision_map):
    """Return the final pathway fate using compact visible labels."""
    decision = str((decision_map or {}).get(record_id, 'included') or 'included')
    if decision == 'included':
        return 'kept'
    if decision.startswith('excluded:'):
        removal_stage = decision.split(':', 1)[1] or 'removed'
        return f'removed:{removal_stage}'
    if decision.startswith('removed:'):
        return decision
    if decision == 'removed':
        return 'removed'
    return 'kept'

def _pair_decision(score, reviewed_outcome='kept', comparison_outcome='kept'):
    """Return the displayed pair decision, distinct from later pathway fate."""
    if not bool(score.get('is_redundant', False)):
        return 'keep_both'
    if str(reviewed_outcome).startswith('removed:'):
        return 'remove_reviewed_pathway'
    if str(comparison_outcome).startswith('removed:'):
        return 'remove_compared_pathway'
    stage = str(score.get('stage', '') or '')
    if stage == 'cross_depth':
        return 'remove_reviewed_pathway'
    return 'remove_compared_pathway'

def _build_algo2_audit_rows(results_by_depth, settings=None):
    """Build Algorithm 2 comparison audit rows with pair scores and final fate."""
    settings = _normalise_algo2_settings(settings)
    base_settings = settings
    rows = []
    record_maps, decision_maps = _build_agent_record_maps(results_by_depth)
    for _depth, payload in _normalise_algo2_results_by_depth(results_by_depth).items():
        payload_scope = str(payload.get('scope', '') or '')
        pipeline_scope = 'final_flat_full_audit' if payload_scope == 'final_flat_full_audit' else 'calibration_depth_gate'
        settings = replace(base_settings, use_llm_adjudicator=False) if pipeline_scope == 'final_flat_full_audit' and base_settings.population_qwen_only else base_settings
        for agent_payload in payload.get('agents', []) or []:
            if not isinstance(agent_payload, dict):
                continue
            agent_id = agent_payload.get('agent_id', '')
            agent_key = str(agent_id)
            record_by_id = record_maps.get(agent_key, {})
            decision_by_id = decision_maps.get(agent_key, {})
            classifier_candidate_position = 0
            for score in agent_payload.get('pair_scores', []) or []:
                if not isinstance(score, dict):
                    continue
                left_id = str(score.get('left_id', '') or '')
                right_id = str(score.get('right_id', '') or '')
                left_record = record_by_id.get(left_id, {})
                right_record = record_by_id.get(right_id, {})
                reviewed_outcome = _pathway_outcome(left_id, decision_by_id)
                comparison_outcome = _pathway_outcome(right_id, decision_by_id)
                score_source = str(score.get('similarity_source', '') or '')
                qwen_score = _safe_float(score.get('bi_encoder_similarity', 0.0) if score_source in {'bi_encoder', 'bi_encoder_gate', 'sts_cross_encoder'} else score.get('similarity_score', 0.0))
                if score_source == 'text_duplicate':
                    qwen_score = None
                    qwen_threshold_decision = 'not_run:text_duplicate'
                elif not settings.use_llm_adjudicator:
                    qwen_threshold_decision = (
                        'above_upper:redundant_without_llm'
                        if qwen_score > float(settings.theta_mu_upper)
                        else 'at_or_below_upper:keep'
                    )
                elif qwen_score < float(settings.theta_mu):
                    qwen_threshold_decision = 'below_threshold:keep'
                elif qwen_score > float(settings.theta_mu_upper):
                    qwen_threshold_decision = 'above_upper:auto_exclude'
                else:
                    qwen_threshold_decision = 'candidate:classifier'
                classifier_batch_index = None
                decision_score = _safe_float(score.get('similarity_score', 0.0))
                stored_classifier_participation = bool(score.get('llm_adjudicated', False) or str(score.get('classifier_request_id', '') or '').strip() or int(score.get('classifier_batch_index', 0) or 0) > 0)
                if stored_classifier_participation:
                    qwen_threshold_decision = 'candidate:classifier:stored_execution'
                is_current_classifier_candidate = score_source != 'text_duplicate' and bool(settings.use_llm_adjudicator) and float(settings.theta_mu) <= decision_score <= float(settings.theta_mu_upper)
                if stored_classifier_participation or is_current_classifier_candidate:
                    stored_batch_index = int(score.get('classifier_batch_index', 0) or 0)
                    classifier_batch_index = stored_batch_index or classifier_candidate_position // max(1, int(settings.llm_prompt_batch_size or 1)) + 1
                    classifier_candidate_position += 1
                rows.append({'agent_id': agent_id, 'pipeline_scope': pipeline_scope, 'comparison_stage': str(score.get('stage', '') or ''), 'structural_relation': str(score.get('structural_relation', '') or ''), 'shared_variables': ', '.join((str(value) for value in score.get('shared_variables', []) or [])), 'comparison_status': str(score.get('comparison_status', 'evaluated') or 'evaluated'), 'skip_reason': str(score.get('skip_reason', '') or ''), 'pathway_under_review': _format_audit_record(left_record, fallback_depth=score.get('left_depth'), fallback_group=score.get('left_group', []), fallback_id=left_id, fallback_text=score.get('left_mechanism', '')), 'compared_against': _format_audit_record(right_record, fallback_depth=score.get('right_depth'), fallback_group=score.get('right_group', []), fallback_id=right_id, fallback_text=score.get('right_mechanism', '')), 'decision_score': _safe_float(score.get('similarity_score', score.get('sts_similarity', 0.0))), 'decision_score_source': str(score.get('similarity_source', '') or ''), 'qwen_score': qwen_score, 'qwen_threshold_decision': qwen_threshold_decision, 'bi_encoder_score': None if score_source == 'text_duplicate' else _safe_float(score.get('bi_encoder_similarity', 0.0)), 'bi_encoder_gate_decision': _bi_encoder_gate_decision(score), 'sts_evaluated': bool(score.get('sts_evaluated', True)), 'sts_score': float(score.get('sts_similarity', 0.0) or 0.0), 'sts_gate_decision': _sts_gate_decision(score, settings), 'llm_review_decision': _llm_review_decision(score, settings), 'classifier_request_id': str(score.get('classifier_request_id', '') or ''), 'classifier_batch_index': classifier_batch_index, 'classifier_batch_position': int(score.get('classifier_batch_position', 0) or 0) or None, 'classifier_batch_size': int(score.get('classifier_batch_size', 0) or 0) or None, 'classifier_attempt_count': int(score.get('classifier_attempt_count', 0) or 0) or None, 'pair_decision': _pair_decision(score, reviewed_outcome, comparison_outcome), 'reviewed_pathway_outcome': reviewed_outcome, 'comparison_pathway_outcome': comparison_outcome, 'representative_or_matched_pathway_id': str(left_record.get('matched_record_id', '') or right_record.get('matched_record_id', '') or '')})
    return rows

def _build_flat_full_audit_rows(final_flat_full_audit, settings=None):
    """Build visible audit rows for the final agent-flat full audit."""
    payload = dict(final_flat_full_audit or {})
    if not payload:
        return []
    return _build_algo2_audit_rows({0: {'scope': 'final_flat_full_audit', 'agents': list(payload.get('agents', []) or [])}}, settings or payload.get('settings', {}))

def _safe_float(value, default=0.0):
    """Return a float without letting malformed diagnostics break charting."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)

def _pathway_mechanism_text(item, fallback=''):
    """Return the operational pathway mechanism from an item or entry."""
    if not isinstance(item, dict):
        return str(fallback or '').strip()
    return str(item.get('mechanism', item.get('reasoning', fallback)) or fallback or '').strip()

def _pathway_explanation_text(item):
    """Return the private explanatory derivation for a pathway item or entry."""
    if not isinstance(item, dict):
        return ''
    return str(item.get('explanation', '') or '').strip()

def _pathway_entries(pathway):
    """Return normalized mechanism/explanation entries for a pathway item."""
    if not isinstance(pathway, dict):
        return []
    entries = pathway.get('entries', [])
    clean_entries = []
    if isinstance(entries, list) and entries:
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            mechanism = _pathway_mechanism_text(entry)
            if not mechanism:
                continue
            clean_entries.append({'mechanism': mechanism, 'explanation': _pathway_explanation_text(entry), 'reasoning': mechanism})
    if clean_entries:
        return clean_entries
    reasonings = pathway.get('reasonings', [])
    if isinstance(reasonings, str):
        reasonings = [reasonings]
    if not isinstance(reasonings, list):
        return []
    for reasoning in reasonings:
        mechanism = str(reasoning or '').strip()
        if mechanism:
            clean_entries.append({'mechanism': mechanism, 'explanation': '', 'reasoning': mechanism})
    return clean_entries

def _resolve_batch_selected_agent_id(previous_selected_id, run_profile_id, batch_rows):
    """Return the best batch-selected profile id after a batch update."""
    agent_ids = [row.get('id') for row in batch_rows or []]
    if not agent_ids:
        return None
    if previous_selected_id in agent_ids:
        return previous_selected_id
    if run_profile_id in agent_ids:
        return run_profile_id
    return agent_ids[0]

def _parse_batch_row(row):
    """Parse one saved batch row back into profile and pathway items."""
    profile = json.loads(row.get('vars_and_values', '{}'))
    variable_names = canonical_profile_variables(profile)
    pathways = json.loads(row.get('pathways', '[]'))
    profile['id'] = row.get('id')
    return {'id': row.get('id'), 'profile': profile, 'variable_names': variable_names, 'pathways': pathways}

def _build_variable_projection(items, variable_names):
    """Project pathways using the same connectivity contract as reports."""
    from pre_simulation.pathway_builder.algorithms.variable_graph import build_variable_projection
    return build_variable_projection(items, variable_names)


def _build_batch_centrality_tables(batch_rows):
    """Compute per-agent and aggregate variable centrality tables."""
    agent_rows = []
    for row in batch_rows or []:
        parsed = _parse_batch_row(row)
        items = parsed['pathways']
        graph = _build_variable_projection(items, parsed['variable_names'])
        degree = nx.degree_centrality(graph)
        betweenness = nx.betweenness_centrality(graph)
        for variable in sorted(graph.nodes):
            agent_rows.append({'agent_id': parsed['id'], 'variable': variable, 'degree_centrality': float(degree.get(variable, 0.0)), 'betweenness_centrality': float(betweenness.get(variable, 0.0))})
    agent_df = pd.DataFrame(agent_rows)
    if agent_df.empty:
        return (agent_df, pd.DataFrame())
    aggregate_df = agent_df.groupby('variable', as_index=False).agg(mean_degree_centrality=('degree_centrality', 'mean'), mean_betweenness_centrality=('betweenness_centrality', 'mean'))
    aggregate_df['degree_rank'] = aggregate_df['mean_degree_centrality'].rank(ascending=False, method='min')
    aggregate_df['betweenness_rank'] = aggregate_df['mean_betweenness_centrality'].rank(ascending=False, method='min')
    aggregate_df['combined_rank'] = (aggregate_df['degree_rank'] + aggregate_df['betweenness_rank']) / 2.0
    aggregate_df = aggregate_df.sort_values(['combined_rank', 'mean_betweenness_centrality', 'mean_degree_centrality', 'variable'], ascending=[True, False, False, True]).reset_index(drop=True)
    return (agent_df, aggregate_df)

def _flatten_pathways_to_profile_string(edges):
    """Render the pathway list as one ``<combo> : <mechanism>`` line per entry.

    Edges (group_size=2) emit a single line. Pathways (group_size>=3) emit one
    line per mechanism entry, repeating the combo so each
    line is independently parseable downstream.
    """
    lines = []
    for item in edges or []:
        kind = item.get('kind')
        if kind == 'edge':
            combo = f"{item.get('source_var')}, {item.get('target_var')}"
            mechanism = _pathway_mechanism_text(item)
            lines.append(f'{combo} : {mechanism}')
        elif kind == 'pathway':
            combo = ', '.join(item.get('variables', []))
            entries = _pathway_entries(item) or [{'mechanism': ''}]
            for entry in entries:
                mechanism = _pathway_mechanism_text(entry)
                lines.append(f'{combo} : {mechanism}')
    return '\n'.join(lines)

def _build_batch_rows_for_profile(profile, edges, variable_names):
    """Return the detailed and normalized batch rows for one profile."""
    var_values_json = json.dumps(_profile_var_value_payload(profile, variable_names))
    row = {'id': profile.get('id'), 'element_id': profile.get('element_id', f"agent-{profile.get('id')}"), 'agent_type': profile.get('agent_type'), 'vars_and_values': var_values_json, 'pathways': json.dumps(edges)}
    normalized_row = {'profile_id': profile.get('id'), 'element_id': profile.get('element_id', f"agent-{profile.get('id')}"), 'agent_type': profile.get('agent_type'), 'profile_var_value': var_values_json, 'profile': _flatten_pathways_to_profile_string(edges)}
    return (row, normalized_row)

def _jsonable_payload(value):
    """Return a JSON-serializable copy of a nested payload."""
    if isinstance(value, dict):
        return {str(key): _jsonable_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_payload(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(value, 'item') and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value

def _dataframe_records(df):
    """Return JSON-friendly records for a dataframe-like value."""
    if df is None or getattr(df, 'empty', True):
        return []
    return _jsonable_payload(df.to_dict(orient='records'))

def _build_memory_pathway_bundle_payload(rows, *, source_run_id=None, sampler_results_by_depth=None, sampler_variable_names=None, algo2_results_by_depth=None, depth_permission_by_depth=None, algo2_settings=None, llm_task_descriptors_memory_pathway=None, calibration=None, calibration_algo2_results_by_depth=None, final_flat_full_audit=None, pathway_order=None):
    """Build the memory-pathway chat and diagnostics JSON bundle."""
    sampler_results_by_depth = sampler_results_by_depth or {}
    algo2_results_by_depth = algo2_results_by_depth or {}
    audit_rows = _build_algo2_audit_rows(algo2_results_by_depth, algo2_settings or {})
    audit_rows.extend(_build_flat_full_audit_rows(final_flat_full_audit, algo2_settings or {}))
    return _jsonable_payload({'schema_version': MEMORY_PATHWAY_BUNDLE_SCHEMA_VERSION, 'created_at': datetime.now().isoformat(timespec='seconds'), 'source_run_id': source_run_id, 'chat_rows': list(rows or []), 'sampler_variable_names': list(sampler_variable_names or []), 'sampler_results_by_depth': dict(sampler_results_by_depth), 'algo2_results_by_depth': dict(algo2_results_by_depth), 'calibration': dict(calibration or {}), 'calibration_algo2_results_by_depth': dict(calibration_algo2_results_by_depth or {}), 'final_flat_full_audit': dict(final_flat_full_audit or {}), 'depth_permission_by_depth': dict(depth_permission_by_depth or {}), 'algo2_settings': dict(algo2_settings or {}), 'llm_task_descriptors_memory_pathway': dict(llm_task_descriptors_memory_pathway or {}), 'pathway_order': dict(pathway_order or {}), 'audit_table_rows': audit_rows, 'display_summaries': {'sampler_survival_rows': _dataframe_records(_build_sampler_survival_dataframe(sampler_results_by_depth)), 'sampler_trace_rows': _dataframe_records(_build_sampler_trace_dataframe(sampler_results_by_depth)), 'algo2_summary_rows': _dataframe_records(_build_algo2_summary_dataframe(algo2_results_by_depth))}})

def _build_enriched_grounding_manifest(controller, rows):
    """Attach completed pathways without allowing identity/profile drift."""
    if controller.get('suppress_canonical_publish'):
        return None
    source_payload = controller.get('source_grounding_manifest')
    if source_payload is None:
        return None
    source = normalize_agent_grounding_manifest(source_payload)
    if source['producer_stage'] != 'profile_builder':
        raise ValueError('Canonical enrichment requires a Profile Builder manifest')
    rows_by_id = {}
    for row in rows or []:
        try:
            profile_id = int(row.get('id'))
        except (TypeError, ValueError) as exc:
            raise ValueError('Pathway output contains an invalid profile id') from exc
        if profile_id in rows_by_id:
            raise ValueError(f'Duplicate pathway output for profile id {profile_id}')
        rows_by_id[profile_id] = row
    source_ids = {agent['source_profile_id'] for agent in source['agents']}
    if set(rows_by_id) != source_ids:
        missing = sorted(source_ids - set(rows_by_id))
        extra = sorted(set(rows_by_id) - source_ids)
        raise ValueError(f'Pathway enrichment population mismatch; missing={missing}, extra={extra}')
    agents = []
    for source_agent in source['agents']:
        row = rows_by_id[source_agent['source_profile_id']]
        try:
            profile = json.loads(str(row.get('vars_and_values') or ''))
            pathways = json.loads(str(row.get('pathways') or '[]'))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid structured pathway output for {source_agent['element_id']}") from exc
        if profile != source_agent['profile']:
            raise ValueError(f"Profile changed during pathway enrichment for {source_agent['element_id']}")
        if str(row.get('element_id')) != source_agent['element_id']:
            raise ValueError(f"element_id changed during pathway enrichment for {source_agent['element_id']}")
        if str(row.get('agent_type')) != source_agent['agent_type']:
            raise ValueError(f"agent_type changed during pathway enrichment for {source_agent['element_id']}")
        try:
            pathways = validate_canonical_pathways(
                pathways,
                canonical_profile_variables(source_agent['profile']),
                max_reasonings_per_group=None,
            )
        except ValueError as exc:
            raise ValueError(
                f"Invalid canonical pathways for {source_agent['element_id']}: {exc}"
            ) from exc
        agents.append({**source_agent, 'pathways': pathways})
    return build_agent_grounding_manifest(run_id=source['run_id'], producer_stage='memory_pathway', source_manifest_fingerprint=source['manifest_fingerprint'], agents=agents)

@dataclass(frozen=True)
class PathwayExecutionContext:
    """Explicit non-serializable services owned by one worker."""
    project_store: PreSimulationProjectStore
    repository: MemoryPathwayRunRepository
    order_store: PathwayOrderBatchStore
    presim_root: Path
    progress_callback: Callable[[dict[str, Any], dict[str, Any]], None] | None = None
    request_observer: Any | None = None


@dataclass(frozen=True)
class PathwayStepOutcome:
    """One Streamlit-free advancement result at an existing safe boundary."""

    kind: str
    phase: str
    result: dict[str, Any] | None = None
    error: str | None = None
    pending_confirmation: dict[str, Any] | None = None


_DURABLE_CONTROLLER_EXCLUDED_KEYS = {'profiles', 'raw_items_by_profile_index', 'items_by_profile_index', 'retained_records_by_profile_index', 'algo2_results_by_depth', 'calibration_algo2_results_by_depth', 'flat_results_by_profile_index', 'final_flat_full_audit', 'rows', 'normalized_rows', 'event_log', '_algo2_scorer', '_algo2_scorer_lock', '_durable_builder_batch_results', '_durable_builder_batch_results_by_profile', '_durable_audit_runtime_cache', '_audit_input_manifest_runtime_cache', '_audit_qwen_selection_runtime_cache', '_legacy_classifier_manifest_runtime_cache', '_execution_context', '_progress_snapshot', '_execution_error', '_result_payload'}

def attach_execution_context(controller: dict[str, Any], context: PathwayExecutionContext) -> dict[str, Any]:
    controller['_execution_context'] = context
    return controller

def _execution_context(controller: dict[str, Any]) -> PathwayExecutionContext:
    context = controller.get('_execution_context')
    if not isinstance(context, PathwayExecutionContext):
        raise RuntimeError('Pathway controller has no execution context')
    return context

def _durable_repository(controller: dict[str, Any]) -> MemoryPathwayRunRepository:
    return _execution_context(controller).repository

def _set_infusion_progress_snapshot(controller, status_text, phase='Queued', error_text='', **metadata):
    """Publish a serializable snapshot without coupling execution to Streamlit."""
    profiles = list(controller.get('profiles', []) or [])
    profile_index = int(controller.get('profile_index', 0) or 0)
    current_profile = profiles[profile_index] if 0 <= profile_index < len(profiles) else None
    snapshot = {'mode': controller.get('mode', 'batch'), 'phase': str(phase), 'status_text': str(status_text or ''), 'error_text': str(error_text or ''), 'completed_steps': int(controller.get('completed_steps', 0) or 0), 'total_steps': int(controller.get('total_steps', 0) or 0), 'profile_index': profile_index, 'total_profiles': len(profiles), 'current_profile_id': current_profile.get('id') if isinstance(current_profile, dict) else None, 'current_group_size': controller.get('group_size'), 'var_depth': int(controller.get('var_depth', 2) or 2), 'event_log': list(controller.get('event_log', []) or [])[-100:]}
    snapshot.update({key: value for key, value in metadata.items() if value is not None})
    if snapshot.get('step_label') in {'', None}:
        snapshot['step_label'] = str(phase)
    controller['_progress_snapshot'] = snapshot
    callback = _execution_context(controller).progress_callback
    if callback is not None:
        callback(controller, snapshot)
    return snapshot

def _publish_sampler_dashboard_state(controller):
    """Dashboard state is projected from durable controller/result data by the UI."""
    return None

def _clear_infusion_run_state(*, clear_progress=False):
    del clear_progress
    return None

def _commit_durable_controller(controller, *, phase=None, artifact_writes=(), artifact_references=None, status=ProjectStatus.RUNNING.value, last_error=None, event_message=None):
    phase = str(phase or controller.get('run_phase') or 'queued')
    controller['run_phase'] = phase
    restored = _durable_repository(controller).commit(str(controller['durable_project_id']), phase=phase, cursor=_durable_cursor_payload(controller), controller=_serialise_durable_controller(controller), progress=dict(controller.get('_progress_snapshot') or {}), artifact_writes=artifact_writes, artifact_references=artifact_references, status=status, last_error=last_error, event_message=event_message)
    controller['durable_run_id'] = restored.checkpoint.run_id
    for key in ('_durable_audit_runtime_cache', '_audit_input_manifest_runtime_cache', '_audit_qwen_selection_runtime_cache', '_legacy_classifier_manifest_runtime_cache'):
        controller.pop(key, None)
    return restored

def _stop_after_durable_builder_wave_failure(controller, *, restored, error_text):
    hydrated = _hydrate_durable_controller(restored, _durable_repository(controller), context=_execution_context(controller))
    controller.clear()
    controller.update(hydrated)
    controller['_execution_error'] = str(error_text)

def _durable_cursor_payload(controller):
    keys = ('run_phase', 'group_size', 'profile_index', 'generation_cursor', 'builder_batch_index', 'pending_reduction_depth', 'audit_agent_index', 'audit_pair_cursor', 'audit_qwen_batch_index', 'audit_classifier_cursor', 'audit_classifier_batch_index', 'audit_global_classifier_batch_index', 'audit_classifier_set_cursor', 'classifier_workload_confirmed', 'classifier_contract_version', 'saving_stage')
    return {key: _jsonable_payload(controller.get(key)) for key in keys if controller.get(key) is not None}

def _serialise_durable_controller(controller):
    return _jsonable_payload({key: value for key, value in dict(controller or {}).items() if key not in _DURABLE_CONTROLLER_EXCLUDED_KEYS})

def _normalise_restored_depth_maps(controller):
    for key in ('selected_groups_by_depth', 'sampler_results_by_depth', 'generation_coverage_by_depth', 'algo2_metrics_by_depth', 'depth_permission_by_depth'):
        payload = controller.get(key)
        if isinstance(payload, dict):
            controller[key] = {int(depth): value for depth, value in payload.items()}

def _artifact_references_by_type(restored, artifact_type):
    matches = []
    for key, raw_reference in (restored.state.get('artifacts') or {}).items():
        try:
            reference = ArtifactReference.from_dict(dict(raw_reference or {}))
        except (TypeError, ValueError):
            continue
        if reference.artifact_type == artifact_type:
            matches.append((str(key), reference))
    return sorted(matches, key=lambda item: item[0])

def _hydrate_durable_controller(restored, repository, *, context=None):
    controller = dict(restored.state.get('controller') or {})
    controller.update(dict(restored.state.get('cursor') or {}))
    frozen = dict(restored.frozen_input or {})
    # Reject inconsistent recorded widths before a resumed worker calls a provider.
    for snapshot in (frozen, controller):
        saved_settings = snapshot.get('algo2_settings') or {}
        if 'bi_encoder_effective_dimensions' in saved_settings:
            _normalise_algo2_settings(saved_settings)
    controller['profiles'] = [dict(profile) for profile in frozen.get('profiles', [])]
    controller['task'] = str(frozen.get('task', controller.get('task', '')) or '')
    controller['durable_project_id'] = restored.checkpoint.project_id
    controller['durable_run_id'] = restored.checkpoint.run_id
    _normalise_restored_depth_maps(controller)
    controller.setdefault('builder_physical_request_sequence', 0)
    controller['pathway_text_merge_token_cap'] = PATHWAY_TEXT_MERGE_TOKEN_CAP
    profiles = controller.get('profiles', []) or []
    controller['raw_items_by_profile_index'] = [[] for _ in profiles]
    controller['items_by_profile_index'] = [[] for _ in profiles]
    controller['retained_records_by_profile_index'] = [[] for _ in profiles]
    controller['algo2_results_by_depth'] = {}
    controller['calibration_algo2_results_by_depth'] = {}
    controller.setdefault('algo2_metrics_by_depth', {})
    controller.setdefault('depth_permission_by_depth', {})
    controller['flat_results_by_profile_index'] = {}
    controller['final_flat_full_audit'] = {}
    controller['rows'] = []
    controller['normalized_rows'] = []
    builder_groups = {}
    for _key, reference in _artifact_references_by_type(restored, 'builder_batch'):
        data = dict(repository.load_artifact_data(restored.checkpoint.project_id, restored.checkpoint.run_id, reference, expected_type='builder_batch') or {})
        group_key = (str(data.get('scope') or ''), int(data.get('depth', 0) or 0), int(data.get('profile_index', 0) or 0))
        builder_groups.setdefault(group_key, []).append(data)
    active_scope = str(controller.get('run_phase') or 'calibration_generation').replace('_generation', '')
    active_depth = int(controller.get('group_size', 2) or 2)
    active_wave = set(_generation_profile_indices(controller))
    active_partial_by_profile = {}
    for (scope, depth, profile_index), batch_payloads in sorted(builder_groups.items(), key=lambda item: (item[0][2], item[0][1], item[0][0])):
        ordered = sorted(batch_payloads, key=lambda payload: int(payload.get('batch_index', 0) or 0))
        expected_count = max([int(payload.get('batch_count', 0) or 0) for payload in ordered] or [0])
        if scope == active_scope and depth == active_depth and (profile_index in active_wave):
            active_partial_by_profile[profile_index] = ordered
        elif expected_count and len(ordered) >= expected_count:
            items, _diagnostic = PathwayBuilderAgent.aggregate_group_batch_results(ordered)
            if 0 <= profile_index < len(profiles):
                controller['raw_items_by_profile_index'][profile_index].extend(items)
    controller['_durable_builder_batch_results_by_profile'] = active_partial_by_profile
    current_profile_index = int(controller.get('profile_index', 0) or 0)
    controller['_durable_builder_batch_results'] = list(active_partial_by_profile.get(current_profile_index, []))
    for _key, reference in _artifact_references_by_type(restored, 'depth_reduction'):
        data = dict(repository.load_artifact_data(restored.checkpoint.project_id, restored.checkpoint.run_id, reference, expected_type='depth_reduction') or {})
        depth = int(data.get('depth', 0) or 0)
        if depth:
            payload = dict(data.get('algo2_payload') or {})
            controller['algo2_results_by_depth'][depth] = payload
            controller['calibration_algo2_results_by_depth'][depth] = payload
            controller['algo2_metrics_by_depth'][depth] = dict(payload.get('metrics', {}) or {})
            permission = dict(data.get('permission') or {})
            if permission:
                controller['depth_permission_by_depth'][depth] = permission
        retained_items = list(data.get('items_by_profile_index', []) or [])
        if retained_items:
            controller['items_by_profile_index'] = retained_items
        retained_records = list(data.get('retained_records_by_profile_index', []) or [])
        if retained_records:
            controller['retained_records_by_profile_index'] = [records_from_dicts(records) for records in retained_records]
    for _key, reference in _artifact_references_by_type(restored, 'audit_agent_result'):
        data = dict(repository.load_artifact_data(restored.checkpoint.project_id, restored.checkpoint.run_id, reference, expected_type='audit_agent_result') or {})
        profile_index = int(data.get('profile_index', 0) or 0)
        if 0 <= profile_index < len(profiles):
            controller['items_by_profile_index'][profile_index] = list(data.get('retained_items', []) or [])
            controller['flat_results_by_profile_index'][profile_index] = dict(data.get('result_payload', {}) or {})
    aggregate_refs = _artifact_references_by_type(restored, 'audit_aggregate')
    if aggregate_refs:
        _key, reference = aggregate_refs[-1]
        controller['final_flat_full_audit'] = dict(repository.load_artifact_data(restored.checkpoint.project_id, restored.checkpoint.run_id, reference, expected_type='audit_aggregate') or {})
    if context is not None:
        attach_execution_context(controller, context)
    controller['_progress_snapshot'] = dict(restored.state.get('progress') or {})
    return controller

def _generation_profile_indices(controller):
    """Return source-row indices scheduled in the active generation phase."""
    return [int(index) for index in controller.get('generation_profile_indices', []) or []]

def _reset_generation_cursor(controller, *, depth=None):
    """Queue the first profile in the active generation cohort."""
    indices = _generation_profile_indices(controller)
    controller['generation_cursor'] = 0
    if depth is not None:
        controller['group_size'] = int(depth)
    controller['profile_index'] = indices[0] if indices else 0
    if controller.get('mode') == 'single':
        retained_buckets = _ensure_controller_profile_buckets(controller)
        controller['current_items'] = list(retained_buckets[0] if retained_buckets else [])
    else:
        controller['current_items'] = []

def _advance_generation_cursor(controller, increment=1):
    """Advance within the active cohort and return whether work remains."""
    indices = _generation_profile_indices(controller)
    cursor = int(controller.get('generation_cursor', 0) or 0) + int(increment)
    controller['generation_cursor'] = cursor
    if cursor >= len(indices):
        return False
    controller['profile_index'] = indices[cursor]
    return True

def _append_infusion_log(controller, message, phase, **metadata):
    """Append one user-facing run event to the active controller."""
    event_log = controller.setdefault('event_log', [])
    entry = {'time': datetime.now().isoformat(timespec='seconds'), 'phase': str(phase), 'message': str(message)}
    for key, value in metadata.items():
        if value is not None:
            entry[key] = value
    event_log.append(entry)
    if len(event_log) > 100:
        del event_log[:-100]
    return entry

def _ensure_controller_profile_buckets(controller):
    """Ensure one retained pathway bucket exists for each profile in the run."""
    profiles = controller.get('profiles', []) or []
    buckets = controller.setdefault('items_by_profile_index', [])
    while len(buckets) < len(profiles):
        buckets.append([])
    return buckets

def _ensure_controller_raw_profile_buckets(controller):
    """Ensure one raw pathway bucket exists for each profile in the run."""
    profiles = controller.get('profiles', []) or []
    buckets = controller.setdefault('raw_items_by_profile_index', [])
    while len(buckets) < len(profiles):
        buckets.append([])
    return buckets

def _estimate_algo2_comparison_rows(current_items, lower_records, depth, settings, agent_id):
    """Estimate the total Algorithm 2 pair-comparison rows for the progress panel."""
    raw_records = flatten_pathway_items(list(current_items or []), agent_id=agent_id, depth=int(depth), max_reasonings_per_group=settings.max_reasonings_per_group)
    by_group = {}
    for record in raw_records:
        by_group.setdefault(record.group, []).append(record)
    same_group_count = sum((comb(len(records), 2) for records in by_group.values() if len(records) >= 2)) if settings.analyze_within_group else 0
    lower_records = list(lower_records or [])
    cross_depth_count = 0
    for current in raw_records:
        current_group = set(current.group)
        for lower in lower_records:
            if int(lower.depth) < int(depth) and current_group.intersection(lower.group):
                cross_depth_count += 1
    same_depth_seen = set()
    for left_index, left in enumerate(raw_records):
        left_group = set(left.group)
        for right in raw_records[left_index + 1:]:
            if left.group == right.group:
                continue
            if not left_group.intersection(right.group):
                continue
            same_depth_seen.add(tuple(sorted((str(left.record_id), str(right.record_id)))))
    return int(same_group_count + cross_depth_count + len(same_depth_seen))

def _ensure_current_depth_sample(controller):
    """Run Algorithm 1 just in time for the active depth."""
    group_size = int(controller.get('group_size', 2) or 2)
    selected_groups_by_depth = controller.setdefault('selected_groups_by_depth', {})
    sampler_results_by_depth = controller.setdefault('sampler_results_by_depth', {})
    if group_size not in selected_groups_by_depth:
        _append_infusion_log(controller, f'Algorithm 1 sampling started for depth {group_size}', 'Algorithm 1 sampling', depth=group_size)
        _set_infusion_progress_snapshot(controller, status_text=f'Algorithm 1 sampling depth {group_size}', phase='Algorithm 1 sampling', depth=group_size)
        selected_groups, sampler_result = _optimise_depth_sample_payload(controller.get('sampler_variable_names', []), group_size, int(controller.get('sample_budget', 12) or 12), controller.get('sampler_schema_fingerprint'))
        validate_selected_groups(selected_groups, controller.get('sampler_variable_names', []), depth=group_size, require_nonempty=True)
        selected_groups_by_depth[group_size] = selected_groups
        sampler_results_by_depth[group_size] = sampler_result
        _append_infusion_log(controller, f"Algorithm 1 depth {group_size}: selected {sampler_result.get('selected_count', len(selected_groups))} / {sampler_result.get('candidate_count', 0)} candidate groups", 'Algorithm 1 sampling', depth=group_size, selected_group_count=len(selected_groups), candidate_count=sampler_result.get('candidate_count', 0))
        _set_infusion_progress_snapshot(controller, status_text=f'Algorithm 1 completed depth {group_size}: {len(selected_groups)} selected groups', phase='Algorithm 1 sampling', depth=group_size, selected_group_count=len(selected_groups))
        _publish_sampler_dashboard_state(controller)
    return selected_groups_by_depth.get(group_size, [])

@dataclass(frozen=True)
class _Algo2ProfileJob:
    """Immutable input for one profile-local Algorithm 2 evaluation."""
    profile_index: int
    profile_id: object
    raw_items_for_depth: tuple
    lower_records: tuple
    comparison_rows_total: int

class _LockedAlgo2Scorer:
    """Serialize access to the model and caches shared by Algorithm 2 agents."""

    def __init__(self, scorer, lock):
        self._scorer = scorer
        self._lock = lock

    def warm_embeddings(self, texts, *, settings):
        warm_embeddings = getattr(self._scorer, 'warm_embeddings', None)
        if not callable(warm_embeddings):
            return None
        with self._lock:
            return warm_embeddings(texts, settings=settings)

    def score_pairs(self, pairs, *, stage, settings):
        with self._lock:
            return self._scorer.score_pairs(pairs, stage=stage, settings=settings)

    def cache_metrics(self):
        cache_metrics = getattr(self._scorer, 'cache_metrics', None)
        if not callable(cache_metrics):
            return {}
        with self._lock:
            return dict(cache_metrics() or {})

def _build_algo2_pair_adjudicator(
    settings,
    llm_descriptor,
    *,
    concurrent_requests=1,
    request_observer=None,
    preview_metadata=None,
):
    """Build an adjudicator whose semaphore caps classifier HTTP requests."""
    router = LLMrouter(request_timeout=llm_descriptor.get('timeout', 120))
    client = router.bind_provider(llm_descriptor['provider'], llm_descriptor['model'])
    return LLMRedundancyAdjudicator(client, batch_size=settings.llm_prompt_batch_size, fail_policy=settings.llm_adjudicator_fail_policy, concurrent_requests=max(1, min(30, int(concurrent_requests or 1))), request_kwargs=dict(llm_descriptor.get('request_kwargs') or {}), request_observer=request_observer, preview_metadata=preview_metadata)

def _classifier_telemetry(adjudicator):
    snapshot = getattr(adjudicator, 'telemetry_snapshot', None)
    if not callable(snapshot):
        return {}
    try:
        return dict(snapshot() or {})
    except Exception:
        return {}

def _evaluate_algo2_profile_job(job, *, completed_depth, settings, scorer, llm_descriptor, request_observer=None, order_id=None):
    """Evaluate one isolated profile without touching controller/session state."""
    progress_state = {}

    def _record_progress(**metadata):
        progress_state.update(metadata)
    pair_adjudicator = None
    if bool(settings.use_llm_adjudicator):
        pair_adjudicator = _build_algo2_pair_adjudicator(
            settings,
            llm_descriptor,
            request_observer=request_observer,
            preview_metadata={
                'order_id': order_id,
                'depth': completed_depth,
                'profiles': [job.profile_id],
            },
        )
    result = evaluate_depth_redundancy(agent_id=job.profile_id, current_items=list(job.raw_items_for_depth), lower_retained_records=list(job.lower_records), depth=completed_depth, settings=settings, scorer=scorer, pair_adjudicator=pair_adjudicator, progress_callback=_record_progress)
    return {'profile_index': job.profile_index, 'result': result, 'progress_state': progress_state}

def _process_completed_depth_redundancy(controller, completed_depth, *, profile_indices=None):
    """Run staged Algorithm 2 for a calibration cohort at one depth."""
    completed_depth = int(completed_depth)
    settings = _normalise_algo2_settings(controller.get('algo2_settings', {}))
    base_scorer = controller.get('_algo2_scorer')
    if base_scorer is None:
        base_scorer = _get_algo2_scorer(settings)
        controller['_algo2_scorer'] = base_scorer
    scorer_lock = controller.get('_algo2_scorer_lock')
    if scorer_lock is None:
        scorer_lock = threading.RLock()
        controller['_algo2_scorer_lock'] = scorer_lock
    scorer = _LockedAlgo2Scorer(base_scorer, scorer_lock)
    llm_descriptor = {}
    if bool(settings.use_llm_adjudicator):
        llm_descriptor = _algo2_llm_descriptor_memory_pathway_from_controller(controller)
        if not llm_descriptor.get('provider') or not llm_descriptor.get('model'):
            raise RuntimeError('Algorithm 2 LLM adjudication is enabled, but the Redundancy Adjudicator LLM configuration is not locked.')
    profiles = controller.get('profiles', []) or []
    if profile_indices is None:
        profile_indices = range(len(profiles))
    profile_indices = tuple(sorted({int(index) for index in profile_indices if 0 <= int(index) < len(profiles)}))
    classifier_concurrency = int(llm_descriptor.get('concurrent_requests', 1) or 1) if bool(settings.use_llm_adjudicator) else 1
    classifier_concurrency = max(1, min(30, classifier_concurrency))
    raw_buckets = _ensure_controller_raw_profile_buckets(controller)
    retained_buckets = _ensure_controller_profile_buckets(controller)
    retained_records_by_profile = controller.setdefault('retained_records_by_profile_index', [[] for _ in profiles])
    while len(retained_records_by_profile) < len(profiles):
        retained_records_by_profile.append([])
    _append_infusion_log(controller, f'Algorithm 2 started for depth {completed_depth} across {len(profile_indices)} calibration agents', 'Algorithm 2 scoring', depth=completed_depth, agent_count=len(profile_indices))
    _set_infusion_progress_snapshot(controller, status_text=f'Algorithm 2 scoring depth {completed_depth} across {len(profile_indices)} calibration agents', phase='Algorithm 2 scoring', depth=completed_depth, agent_count=len(profile_indices), agent_ids=[profiles[index].get('id', index) for index in profile_indices], concurrent_requests=classifier_concurrency)
    profile_jobs = []
    for profile_index in profile_indices:
        profile = profiles[profile_index]
        profile_id = profile.get('id', profile_index)
        raw_items_for_depth = [item for item in (raw_buckets[profile_index] if profile_index < len(raw_buckets) else []) if int(item.get('group_size', 0) or 0) == completed_depth]
        current_records = flatten_pathway_items(raw_items_for_depth, agent_id=profile_id, depth=completed_depth, max_reasonings_per_group=settings.max_reasonings_per_group)
        lower_records = [record for record in retained_records_by_profile[profile_index] if int(record.depth) < completed_depth]
        comparison_rows_total = _estimate_algo2_comparison_rows(raw_items_for_depth, lower_records, completed_depth, settings, profile_id)
        profile_jobs.append(_Algo2ProfileJob(profile_index=profile_index, profile_id=profile_id, raw_items_for_depth=tuple(raw_items_for_depth), lower_records=tuple(lower_records), comparison_rows_total=comparison_rows_total))
    # The scoring boundary prepares only unresolved text pairs after the
    # agent-local text duplicate pass; do not eagerly embed all pair endpoints.
    for job in profile_jobs:
        _append_infusion_log(controller, f'Scoring redundancy for agent {job.profile_id} at depth {completed_depth}', 'Algorithm 2 scoring', depth=completed_depth, agent_index=job.profile_index, agent_id=job.profile_id, raw_item_count=len(job.raw_items_for_depth), concurrent_requests=classifier_concurrency)
    evaluated_by_profile_index = {}
    classifier_telemetry = {}
    if bool(settings.use_llm_adjudicator) and str(settings.comparison_mode or '').strip().lower() == 'full_audit':
        pooled_adjudicator = _build_algo2_pair_adjudicator(
            settings,
            llm_descriptor,
            concurrent_requests=classifier_concurrency,
            request_observer=_execution_context(controller).request_observer,
            preview_metadata={
                'order_id': controller.get('pathway_order_id'),
                'depth': completed_depth,
                'profiles': [job.profile_id for job in profile_jobs],
            },
        )
        progress_states = {job.profile_index: {} for job in profile_jobs}
        cohort_jobs = []
        for job in profile_jobs:
            progress_state = progress_states[job.profile_index]

            def _record_progress(_state=progress_state, **metadata):
                _state.update(metadata)
            cohort_jobs.append({'profile_index': job.profile_index, 'agent_id': job.profile_id, 'current_items': list(job.raw_items_for_depth), 'lower_retained_records': list(job.lower_records), 'depth': completed_depth, 'progress_callback': _record_progress})
        cohort_results = evaluate_depth_redundancy_full_audit_cohort(jobs=cohort_jobs, settings=settings, scorer=scorer, pair_adjudicator=pooled_adjudicator)
        for job, result in zip(profile_jobs, cohort_results):
            evaluated_by_profile_index[job.profile_index] = {'profile_index': job.profile_index, 'result': result, 'progress_state': progress_states[job.profile_index]}
        classifier_telemetry = _classifier_telemetry(pooled_adjudicator)
    elif bool(settings.use_llm_adjudicator) and classifier_concurrency > 1 and (len(profile_jobs) > 1):
        executor = ThreadPoolExecutor(max_workers=classifier_concurrency, thread_name_prefix='algo2-classifier')
        futures = {}
        try:
            for job in profile_jobs:
                future = executor.submit(_evaluate_algo2_profile_job, job, completed_depth=completed_depth, settings=settings, scorer=scorer, llm_descriptor=llm_descriptor, request_observer=_execution_context(controller).request_observer, order_id=controller.get('pathway_order_id'))
                futures[future] = job.profile_index
            for future in as_completed(futures):
                evaluated = future.result()
                evaluated_by_profile_index[evaluated['profile_index']] = evaluated
        except BaseException:
            for future in futures:
                future.cancel()
            raise
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
    else:
        for job in profile_jobs:
            evaluated = _evaluate_algo2_profile_job(job, completed_depth=completed_depth, settings=settings, scorer=scorer, llm_descriptor=llm_descriptor, request_observer=_execution_context(controller).request_observer, order_id=controller.get('pathway_order_id'))
            evaluated_by_profile_index[evaluated['profile_index']] = evaluated
    if settings.depth_stop_rule == NOVELTY_DEPTH_STOP_RULE:
        if not profile_jobs or set(evaluated_by_profile_index) != {job.profile_index for job in profile_jobs}:
            raise CalibrationReviewError('Incomplete calibration cohort review. Retry the depth review.')
        expected_groups = {tuple(sorted(group)) for group in controller.get('selected_groups_by_depth', {}).get(completed_depth, [])}
        for job in profile_jobs:
            result = evaluated_by_profile_index[job.profile_index]['result']
            validate_calibration_result(result, settings)
            if not expected_groups or {record.group for record in result.raw_records} != expected_groups:
                raise CalibrationReviewError('Incomplete generation coverage. Retry the depth review.')
    depth_results = []
    agent_payloads = []
    jobs_by_profile_index = {job.profile_index: job for job in profile_jobs}
    for profile_index in sorted(evaluated_by_profile_index):
        job = jobs_by_profile_index[profile_index]
        profile_id = job.profile_id
        lower_records = list(job.lower_records)
        comparison_rows_total = job.comparison_rows_total
        result = evaluated_by_profile_index[profile_index]['result']
        controller['profile_index'] = profile_index
        _append_infusion_log(controller, f"Agent {profile_id} retained {result.metrics.get('retained_count', 0)} / {result.metrics.get('raw_count', 0)} paths; removed {result.metrics.get('removed_count', 0)}", 'Algorithm 2 scoring', depth=completed_depth, agent_index=profile_index, agent_id=profile_id, raw_count=result.metrics.get('raw_count', 0), retained_count=result.metrics.get('retained_count', 0), removed_count=result.metrics.get('removed_count', 0))
        _set_infusion_progress_snapshot(controller, status_text='', phase='Algorithm 2 scoring', step_label='Algorithm 2 complete', depth=completed_depth, agent_index=profile_index, agent_id=profile_id, processed_comparison_rows=comparison_rows_total, comparison_rows_total=comparison_rows_total, metrics=dict(result.metrics), concurrent_requests=classifier_concurrency)
        depth_results.append(result)
        retained_records_by_profile[profile_index] = lower_records + list(result.retained_records)
        retained_buckets[profile_index] = [item for item in (retained_buckets[profile_index] if profile_index < len(retained_buckets) else []) if int(item.get('group_size', 0) or 0) < completed_depth] + list(result.retained_items)
        agent_payloads.append({'agent_id': profile_id, 'metrics': dict(result.metrics), 'raw_records': records_to_dicts(result.raw_records), 'retained_records': records_to_dicts(result.retained_records), 'removed_records': records_to_dicts(result.removed_records), 'pair_scores': pair_scores_to_dicts(result.pair_scores)})
    previous_metrics_by_depth = controller.setdefault('algo2_metrics_by_depth', {})
    previous_depths = [int(depth) for depth in previous_metrics_by_depth if int(depth) < completed_depth]
    previous_efficiency = None
    if previous_depths:
        previous_efficiency = previous_metrics_by_depth[max(previous_depths)].get('efficiency')
    metrics = aggregate_depth_metrics(depth_results, depth=completed_depth, sample_budget=int(controller.get('sample_budget', 1) or 1), previous_efficiency=previous_efficiency)
    if classifier_telemetry:
        metrics.update(classifier_telemetry)
        metrics['classifier_request_count_scope'] = 'global_logical_batches'
    _append_infusion_log(controller, f"Depth {completed_depth} metrics: XRed={metrics.get('xred', 0.0):.3f}, KRate={metrics.get('k_rate', 0.0):.3f}, DeltaEff={metrics.get('delta_efficiency', 0.0):.3f}", 'Algorithm 2 scoring', depth=completed_depth, metrics=metrics)
    _set_infusion_progress_snapshot(controller, status_text=f"Algorithm 2 metrics ready for depth {completed_depth}: XRed={metrics.get('xred', 0.0):.3f}, KRate={metrics.get('k_rate', 0.0):.3f}", phase='Algorithm 2 scoring', depth=completed_depth, metrics=metrics)
    previous_metrics_by_depth[completed_depth] = metrics
    payload = {'depth': completed_depth, 'scope': 'calibration_subset', 'metrics': metrics, 'agents': agent_payloads, 'settings': _algo2_settings_to_payload(settings), 'classifier_telemetry': classifier_telemetry}
    controller.setdefault('algo2_results_by_depth', {})[completed_depth] = payload
    controller.setdefault('calibration_algo2_results_by_depth', {})[completed_depth] = payload
    if controller.get('mode') == 'single':
        controller['current_items'] = list(retained_buckets[0] if retained_buckets else [])
    return payload

def _record_depth_permission(controller, completed_depth):
    """Run calibration Algorithm 2, then record next-depth permission."""
    result_payload = _process_completed_depth_redundancy(controller, completed_depth, profile_indices=controller.get('calibration_profile_indices', ()))
    settings = _normalise_algo2_settings(controller.get('algo2_settings', {}))
    recent_history = [bool(permission.get('stop_indicator', False)) for depth, permission in sorted((controller.get('depth_permission_by_depth', {}) or {}).items(), key=lambda item: int(item[0])) if int(depth) >= 3]
    _append_infusion_log(controller, f'Depth gate evaluating next step after depth {completed_depth}', 'Depth gate', depth=int(completed_depth), metrics=result_payload.get('metrics', {}))
    _set_infusion_progress_snapshot(controller, status_text=f'Depth gate evaluating depth {completed_depth}', phase='Depth gate', step_label='Evaluating next-depth permission', depth=int(completed_depth), metrics=result_payload.get('metrics', {}))
    permission = decide_depth_permission(completed_depth=int(completed_depth), max_depth=int(controller.get('var_depth', 2) or 2), metrics=result_payload.get('metrics', {}), settings=settings, recent_stop_history=recent_history, permission_history=controller.get('depth_permission_by_depth', {}))
    controller.setdefault('depth_permission_by_depth', {})[int(completed_depth)] = permission
    decision = 'allowed' if permission.get('can_continue') else 'stopped'
    permission_text = permission.get('explanation') or _depth_permission_explanation(permission.get('reason'))
    _append_infusion_log(controller, f'Next depth {decision}. {permission_text}', 'Depth gate', depth=int(completed_depth), next_depth=permission.get('next_depth'), can_continue=permission.get('can_continue'), reason=permission.get('reason'))
    _set_infusion_progress_snapshot(controller, status_text=f'Next depth {decision}. {permission_text}', phase='Depth gate', step_label='Evaluating next-depth permission', depth=int(completed_depth), next_depth=permission.get('next_depth'), metrics=result_payload.get('metrics', {}))
    _publish_sampler_dashboard_state(controller)
    return permission

def _normalise_pathway_builder_llm_descriptor_memory_pathway(descriptor, *, concurrent_requests_default=1):
    """Keep task router settings compact and controller-safe."""
    descriptor = dict(descriptor or {})
    try:
        timeout = int(descriptor.get('timeout', 120))
    except (TypeError, ValueError):
        timeout = 120
    request_kwargs = descriptor.get('request_kwargs')
    if not isinstance(request_kwargs, dict):
        request_kwargs = {}
    provider = str(descriptor.get('provider') or '').strip().lower()
    requested_concurrent_requests = _clamp_int(descriptor.get('concurrent_requests', concurrent_requests_default), 1, 30)
    concurrent_requests = requested_concurrent_requests
    if provider not in ASYNC_PROVIDERS:
        concurrent_requests = 1
    return {'provider': descriptor.get('provider'), 'model': descriptor.get('model'), 'timeout': timeout, 'request_kwargs': dict(request_kwargs), 'concurrent_requests': concurrent_requests}

def _pathway_builder_llm_descriptor_memory_pathway_from_controller(controller):
    descriptor = controller.get('pathway_builder_llm_descriptor_memory_pathway') or (controller.get('llm_task_descriptors_memory_pathway') or {}).get('pathway_builder') or controller.get('llm_descriptor') or {}
    return _normalise_pathway_builder_llm_descriptor_memory_pathway(descriptor)

def _algo2_llm_descriptor_memory_pathway_from_controller(controller):
    descriptor = controller.get('algo2_llm_descriptor_memory_pathway') or (controller.get('llm_task_descriptors_memory_pathway') or {}).get('redundancy_adjudicator') or controller.get('llm_descriptor') or {}
    return _normalise_pathway_builder_llm_descriptor_memory_pathway(descriptor, concurrent_requests_default=4)

def _normalise_llm_task_descriptors_memory_pathway(descriptors):
    """Return compact descriptors keyed by memory-pathway LLM task."""
    descriptors = dict(descriptors or {})
    normalised = {}
    for task_key in LLM_TASK_LABELS_MEMORY_PATHWAY:
        descriptor = descriptors.get(task_key)
        if descriptor:
            default_concurrency = 4 if task_key == 'redundancy_adjudicator' else 1
            normalised[task_key] = _normalise_pathway_builder_llm_descriptor_memory_pathway(descriptor, concurrent_requests_default=default_concurrency)
        else:
            normalised[task_key] = None
    return normalised

def _pathway_builder_request_kwargs_memory_pathway(controller):
    descriptor = _pathway_builder_llm_descriptor_memory_pathway_from_controller(controller)
    return dict(descriptor.get('request_kwargs') or {})

def _pathway_builder_concurrent_requests_memory_pathway(controller):
    descriptor = _pathway_builder_llm_descriptor_memory_pathway_from_controller(controller)
    return _clamp_int(descriptor.get('concurrent_requests', 1), 1, 30)

def _pathway_builder_requested_concurrency_memory_pathway(controller):
    configured = controller.get('pathway_builder_requested_concurrency')
    if configured is not None:
        return _clamp_int(configured, 1, 30)
    descriptor = _pathway_builder_llm_descriptor_memory_pathway_from_controller(controller)
    return _clamp_int(descriptor.get('concurrent_requests', 1), 1, 30)

def _durable_builder_wave_profile_indices(controller):
    """Return the bounded source-profile indices in the active durable wave."""
    indices = _generation_profile_indices(controller)
    cursor = max(0, int(controller.get('generation_cursor', 0) or 0))
    if cursor >= len(indices):
        return []
    requested = _pathway_builder_concurrent_requests_memory_pathway(controller)
    return indices[cursor:min(len(indices), cursor + requested)]

def _new_infusion_controller(mode, profiles, task, var_depth, pathway_builder_llm_descriptor_memory_pathway, sample_budget=12, pathway_combination_batch_size=DEFAULT_PATHWAY_COMBINATION_BATCH_SIZE, algo2_settings=None, algo2_llm_descriptor_memory_pathway=None, llm_task_descriptors_memory_pathway=None, calibration_fraction=0.05, runtime_values=None, sampler_variable_names=None, sampler_schema_fingerprint=None):
    """Build the session-state controller for a new infusion run."""
    runtime_values = dict(runtime_values or {})
    profiles = [dict(profile) for profile in profiles or []]
    total_profiles = len(profiles)
    total_depth_steps = max(1, int(var_depth) - 1)
    run_profile = runtime_values.get('run_profile') or (profiles[0] if profiles else {})
    variable_names = list(sampler_variable_names or [])
    if not variable_names:
        raise ValueError('A catalog-authoritative sampler variable schema is required.')
    variable_names = canonical_profile_variables({name: None for name in variable_names}, minimum=2)
    for profile_index, profile in enumerate(profiles):
        try:
            project_profile_values(profile, variable_names)
        except ValueError as exc:
            raise ValueError(f'Profile {profile_index} differs from the sampler schema: {exc}') from exc
    if not sampler_schema_fingerprint:
        raise ValueError('A catalog-authoritative sampler schema fingerprint is required.')
    settings = replace(_normalise_algo2_settings(algo2_settings), comparison_mode='full_audit', use_llm_adjudicator=True, llm_adjudicator_fail_policy='include')
    calibration_settings = CalibrationSettings(fraction=calibration_fraction, minimum_profiles=1, maximum_profiles=100)
    calibration_selection = select_calibration_profiles(
        profiles,
        calibration_settings,
        variable_names=variable_names,
    )
    calibration_indices = list(calibration_selection.selected_profile_indices)
    calibration_index_set = set(calibration_indices)
    population_indices = [index for index in range(total_profiles) if index not in calibration_index_set]
    initial_profile_index = calibration_indices[0] if calibration_indices else 0
    pathway_builder_llm_descriptor_memory_pathway_normalized = _normalise_pathway_builder_llm_descriptor_memory_pathway(pathway_builder_llm_descriptor_memory_pathway)
    if llm_task_descriptors_memory_pathway is None:
        llm_task_descriptors_memory_pathway = {'pathway_builder': pathway_builder_llm_descriptor_memory_pathway, 'redundancy_adjudicator': algo2_llm_descriptor_memory_pathway, 'planner': None, 'decomposition': None, 'chat': None}
    llm_task_descriptors_memory_pathway_normalized = _normalise_llm_task_descriptors_memory_pathway(llm_task_descriptors_memory_pathway)
    algo2_llm_descriptor_memory_pathway_normalized = llm_task_descriptors_memory_pathway_normalized.get('redundancy_adjudicator')
    controller = {'mode': mode, 'profiles': profiles, 'task': task, 'var_depth': int(var_depth), 'sample_budget': int(sample_budget), 'pathway_combination_batch_size': max(1, int(pathway_combination_batch_size or DEFAULT_PATHWAY_COMBINATION_BATCH_SIZE)), 'algo2_settings': _algo2_settings_to_payload(settings), 'classifier_contract_version': CLASSIFIER_CONTRACT_VERSION, 'sampler_variable_names': variable_names, 'sampler_schema_fingerprint': str(sampler_schema_fingerprint), 'selected_groups_by_depth': {}, 'sampler_results_by_depth': {}, 'generation_coverage_by_depth': {}, 'algo2_results_by_depth': {}, 'calibration_algo2_results_by_depth': {}, 'algo2_metrics_by_depth': {}, 'depth_permission_by_depth': {}, 'run_phase': 'calibration_generation', 'calibration_settings': {'fraction': calibration_selection.settings.fraction, 'minimum_profiles': calibration_selection.settings.minimum_profiles, 'maximum_profiles': calibration_selection.settings.maximum_profiles, 'strategy': calibration_selection.settings.strategy}, 'calibration_profile_indices': calibration_indices, 'calibration_agent_ids': list(calibration_selection.selected_agent_ids), 'population_profile_indices': population_indices, 'generation_profile_indices': calibration_indices, 'generation_cursor': 0, 'calibrated_depth': None, 'calibration_stop_reason': '', 'population_generation_depth': None, 'flat_results_by_profile_index': {}, 'flat_aggregate_metrics': {}, 'profile_index': initial_profile_index, 'group_size': 2, 'current_items': [], 'items_by_profile_index': [[] for _ in profiles], 'raw_items_by_profile_index': [[] for _ in profiles], 'retained_records_by_profile_index': [[] for _ in profiles], 'unparsed_response_count': 0, 'rows': [], 'normalized_rows': [], 'completed_steps': 0, 'total_steps': max(1, len(calibration_indices) * total_depth_steps + total_profiles), 'total_depth_steps': total_depth_steps, 'pathway_builder_llm_descriptor_memory_pathway': dict(pathway_builder_llm_descriptor_memory_pathway_normalized), 'pathway_builder_requested_concurrency': _clamp_int(dict(pathway_builder_llm_descriptor_memory_pathway or {}).get('concurrent_requests', 1), 1, 30), 'algo2_llm_descriptor_memory_pathway': dict(algo2_llm_descriptor_memory_pathway_normalized) if algo2_llm_descriptor_memory_pathway_normalized else None, 'llm_task_descriptors_memory_pathway': dict(llm_task_descriptors_memory_pathway_normalized), 'llm_descriptor': dict(pathway_builder_llm_descriptor_memory_pathway_normalized), 'previous_selected_id': runtime_values.get('batch_selected_agent_id'), 'run_profile_id': run_profile.get('id'), 'source_run_id': runtime_values.get('infusion_input_run_id'), 'source_grounding_manifest': _jsonable_payload(runtime_values.get('infusion_input_manifest'))}
    controller['builder_physical_request_sequence'] = 0
    controller['pathway_text_merge_token_cap'] = PATHWAY_TEXT_MERGE_TOKEN_CAP
    return controller

def _aggregate_normalized_rows(rows):
    normalized_rows = []
    for row in rows or []:
        profile = json.loads(str(row.get('vars_and_values') or '{}'))
        pathways = json.loads(str(row.get('pathways') or '[]'))
        source_profile = {'id': row.get('id'), 'element_id': row.get('element_id'), 'agent_type': row.get('agent_type'), **profile}
        _detailed, normalized = _build_batch_rows_for_profile(source_profile, pathways, list(profile.keys()))
        normalized_rows.append(normalized)
    return normalized_rows

def _validate_order_publication_payload(aggregate, normalized_rows, bundle_payload):
    """Fail before publication if manifest, CSV rows, and bundle disagree."""
    manifest = normalize_agent_grounding_manifest(aggregate.get('manifest'))
    rows = list(aggregate.get('rows') or [])
    if len(rows) != len(manifest['agents']) or len(normalized_rows) != len(rows):
        raise PathwayOrderError('Pathway publication row counts do not agree.')
    if list((rows[0] if rows else {key: None for key in DETAILED_PATHWAY_COLUMNS}).keys()) != DETAILED_PATHWAY_COLUMNS:
        raise PathwayOrderError('Detailed Pathway CSV columns changed.')
    if list((normalized_rows[0] if normalized_rows else {key: None for key in SIMULATION_READY_COLUMNS}).keys()) != SIMULATION_READY_COLUMNS:
        raise PathwayOrderError('Simulation-ready Pathway CSV columns changed.')
    if list(bundle_payload.get('chat_rows') or []) != rows:
        raise PathwayOrderError('Pathway bundle rows differ from detailed CSV rows.')
    for position, (agent_payload, row, normalized) in enumerate(zip(manifest['agents'], rows, normalized_rows)):
        if int(row.get('id')) != int(agent_payload['source_profile_id']):
            raise PathwayOrderError(f'Pathway publication order drifted at row {position}.')
        if str(row.get('element_id')) != agent_payload['element_id'] or str(row.get('agent_type')) != agent_payload['agent_type']:
            raise PathwayOrderError(f'Pathway publication identity drifted at row {position}.')
        try:
            row_profile = json.loads(str(row.get('vars_and_values') or ''))
            row_pathways = json.loads(str(row.get('pathways') or '[]'))
            normalized_profile = json.loads(str(normalized.get('profile_var_value') or ''))
        except json.JSONDecodeError as exc:
            raise PathwayOrderError(f'Pathway publication row {position} contains invalid JSON.') from exc
        if row_profile != agent_payload['profile'] or normalized_profile != agent_payload['profile']:
            raise PathwayOrderError(f'Pathway publication profile drifted at row {position}.')
        if row_pathways != agent_payload.get('pathways'):
            raise PathwayOrderError(f'Pathway publication representations disagree at row {position}.')
        if int(normalized.get('profile_id')) != int(agent_payload['source_profile_id']):
            raise PathwayOrderError(f'Simulation-ready profile id drifted at row {position}.')
        if str(normalized.get('element_id')) != agent_payload['element_id'] or str(normalized.get('agent_type')) != agent_payload['agent_type']:
            raise PathwayOrderError(f'Simulation-ready identity drifted at row {position}.')
    return manifest

def _calibration_bundle_payload(controller):
    settings = dict(controller.get('calibration_settings', {}) or {})
    return {'strategy': settings.get('strategy', 'deterministic_diverse'), 'requested_fraction': float(settings.get('fraction', 0.05) or 0.05), 'minimum_profiles': int(settings.get('minimum_profiles', 1) or 1), 'maximum_profiles': int(settings.get('maximum_profiles', 100) or 100), 'population_count': len(controller.get('profiles', []) or []), 'selected_count': len(controller.get('calibration_profile_indices', []) or []), 'selected_profile_indices': list(controller.get('calibration_profile_indices', []) or []), 'selected_agent_ids': list(controller.get('calibration_agent_ids', []) or []), 'calibrated_depth': controller.get('calibrated_depth'), 'stop_reason': str(controller.get('calibration_stop_reason', '') or ''), 'stop_explanation': calibration_stop_explanation(controller)}

def _transition_to_flat_full_audit(controller):
    controller['run_phase'] = 'flat_full_audit'
    controller['generation_profile_indices'] = []
    controller['generation_cursor'] = 0
    controller['profile_index'] = 0
    controller['current_items'] = []
    _append_infusion_log(controller, 'All raw pathway generation is complete; final flat full audit queued', 'Flat full audit', calibrated_depth=controller.get('calibrated_depth'), agent_count=len(controller.get('profiles', []) or []))
    _set_infusion_progress_snapshot(controller, status_text='Preparing final flat full audit for every agent', phase='Flat full audit', step_label='Preparing embedding full-audit scoring', depth=controller.get('calibrated_depth'), agent_count=len(controller.get('profiles', []) or []))

def _finalize_durable_completed_infusion(controller):
    """Atomically publish the completed products inside the active project run."""
    repository = _durable_repository(controller)
    project_id = str(controller['durable_project_id'])
    run_id = str(controller['durable_run_id'])
    restored = repository.restore(project_id)
    if restored.checkpoint.run_id != run_id:
        raise RuntimeError('The active project run changed before output saving.')
    profile_buckets = _ensure_controller_profile_buckets(controller)
    if not controller.get('rows'):
        for profile_index, profile in enumerate(controller.get('profiles', []) or []):
            row, normalized_row = _build_batch_rows_for_profile(profile, profile_buckets[profile_index] if profile_index < len(profile_buckets) else [], controller.get('sampler_variable_names', []))
            controller.setdefault('rows', []).append(row)
            controller.setdefault('normalized_rows', []).append(normalized_row)
    rows = list(controller.get('rows', []) or [])
    normalized_rows = list(controller.get('normalized_rows', []) or [])
    bundle_payload = _build_memory_pathway_bundle_payload(rows, source_run_id=controller.get('source_run_id'), sampler_results_by_depth=controller.get('sampler_results_by_depth', {}), sampler_variable_names=controller.get('sampler_variable_names', []), algo2_results_by_depth=controller.get('algo2_results_by_depth', {}), depth_permission_by_depth=controller.get('depth_permission_by_depth', {}), algo2_settings=controller.get('algo2_settings', {}), llm_task_descriptors_memory_pathway=controller.get('llm_task_descriptors_memory_pathway', {}), calibration=_calibration_bundle_payload(controller), calibration_algo2_results_by_depth=controller.get('calibration_algo2_results_by_depth', {}), final_flat_full_audit=controller.get('final_flat_full_audit', {}), pathway_order={'batch_run_id': controller.get('pathway_batch_run_id'), 'order_id': controller.get('pathway_order_id'), 'agent_type': controller.get('pathway_order_agent_type')} if controller.get('pathway_order_id') else None)
    csv_text = pd.DataFrame(rows).to_csv(index=False)
    normalized_text = pd.DataFrame(normalized_rows).to_csv(index=False)
    paths = repository.store.run_paths(project_id, run_id)
    project_paths = {'output.pathways_csv': paths.pathways_csv, 'output.simulation_ready_csv': paths.simulation_ready_csv}
    _set_infusion_progress_snapshot(controller, status_text='Writing durable pathway CSV', phase='Saving', step_label='Writing pathway CSV', progress_minor_key='saving.pathways')
    AtomicTextFile(project_paths['output.pathways_csv']).write(csv_text)
    _set_infusion_progress_snapshot(controller, status_text='Writing durable simulation-ready CSV', phase='Saving', step_label='Writing simulation-ready CSV', progress_minor_key='saving.simulation')
    AtomicTextFile(project_paths['output.simulation_ready_csv']).write(normalized_text)
    _set_infusion_progress_snapshot(controller, status_text='Writing durable memory-pathway bundle', phase='Saving', step_label='Writing memory-pathway bundle', progress_minor_key='saving.bundle')
    bundle_stored = atomic_write_json_gzip(paths.bundle_json, bundle_payload)
    project_paths['output.bundle_json'] = bundle_stored.path
    enriched_manifest = _build_enriched_grounding_manifest(controller, rows)
    canonical_grounding_path = None
    # Type-scoped order children are staged inputs.  Only the parent batch may
    # replace the canonical interstage handoff after every order validates.
    if enriched_manifest is not None and not controller.get('pathway_order_id'):
        repo_root = Path(__file__).resolve().parents[3]
        canonical_grounding_path = agent_grounding_memory_pathway_path(repo_root, enriched_manifest['run_id'])
        write_agent_grounding_manifest(canonical_grounding_path, enriched_manifest)
        controller['canonical_grounding_manifest_path'] = str(canonical_grounding_path.resolve())
    _set_infusion_progress_snapshot(controller, status_text='Registering output artifacts and final checkpoint', phase='Saving', step_label='Committing durable checkpoint', progress_minor_key='saving.checkpoint')
    references = {key: repository.register_plain_file(project_id, run_id, relative_path=paths.relative(path), artifact_type=key.rsplit('.', 1)[-1]) for key, path in project_paths.items()}
    chat_profile_writes = build_chat_profile_artifact_writes(rows)
    controller['run_phase'] = 'complete'
    _set_infusion_progress_snapshot(controller, status_text=f'Run complete — {len(rows)} profiles saved', phase='Complete', step_label='All output files committed')
    _commit_durable_controller(controller, phase='complete', artifact_writes=chat_profile_writes, artifact_references=references, status=ProjectStatus.COMPLETED.value, event_message=f'Run completed with {len(rows)} profile rows')
    _publish_sampler_dashboard_state(controller)
    agent_centrality_df, aggregate_centrality_df = _build_batch_centrality_tables(rows)
    controller['_result_payload'] = {
        'run_id': run_id,
        'rows': rows,
        'normalized_rows': normalized_rows,
        'paths': {
            'pathways_csv': str(paths.pathways_csv.resolve()),
            'simulation_ready_csv': str(paths.simulation_ready_csv.resolve()),
            'bundle_json': str(bundle_stored.path.resolve()),
            'canonical_grounding_manifest': (
                str(canonical_grounding_path.resolve())
                if canonical_grounding_path is not None
                else None
            ),
        },
        'agent_centrality_rows': _dataframe_records(agent_centrality_df),
        'aggregate_centrality_rows': _dataframe_records(aggregate_centrality_df),
        'execution_contract': pathway_order_execution_contract(controller),
    }
    _clear_infusion_run_state()

def _record_pathway_builder_generation_result_memory_pathway(controller, *, group_size, profile_index, profile, new_items, parse_diagnostic):
    """Apply one builder-agent result to controller state."""
    parse_diagnostic = dict(parse_diagnostic or {})
    new_items = list(new_items or [])
    if parse_diagnostic.get('status') != 'parsed' or int(parse_diagnostic.get('missing_count', 0) or 0):
        raise RuntimeError(
            f"Incomplete Pathway generation for agent {profile.get('id')} depth {group_size}: "
            f"missing={parse_diagnostic.get('missing_groups', [])}"
        )
    coverage_by_depth = controller.setdefault('generation_coverage_by_depth', {})
    depth_coverage = coverage_by_depth.setdefault(int(group_size), {})
    agent_id = str(profile.get('id'))
    depth_coverage[agent_id] = {
        'status': 'parsed',
        'expected_count': int(parse_diagnostic.get('expected_count', 0) or 0),
        'accepted_count': int(parse_diagnostic.get('accepted_count', 0) or 0),
        'rejected_count': int(parse_diagnostic.get('rejected_count', 0) or 0),
        'duplicate_count': int(parse_diagnostic.get('duplicate_count', 0) or 0),
        'missing_count': 0,
        'missing_groups': [],
        'accepted_groups': list(parse_diagnostic.get('accepted_groups', []) or []),
        'provider_batch_count': int(parse_diagnostic.get('batch_count', 1) or 1),
        'unparsed_batch_count': int(
            parse_diagnostic.get('unparsed_batch_count', 0) or 0
        ),
    }
    unparsed_increment = int(parse_diagnostic.get('unparsed_batch_count', 1 if parse_diagnostic.get('unparsed') else 0) or 0)
    _append_infusion_log(controller, f"Parsed agent {profile.get('id')} depth {group_size}: {parse_diagnostic.get('status', 'unknown')} ({parse_diagnostic.get('kept_count', len(new_items))} kept)", 'LLM generation', depth=group_size, agent_index=profile_index, agent_id=profile.get('id'), parse_status=parse_diagnostic.get('status', 'unknown'), kept_count=parse_diagnostic.get('kept_count', len(new_items)), unparsed=bool(parse_diagnostic.get('unparsed')), batch_count=parse_diagnostic.get('batch_count'), unparsed_batch_count=parse_diagnostic.get('unparsed_batch_count'))
    raw_profile_buckets = _ensure_controller_raw_profile_buckets(controller)
    profile_buckets = _ensure_controller_profile_buckets(controller)
    if profile_index < len(raw_profile_buckets):
        raw_profile_buckets[profile_index].extend(new_items)
    if controller.get('mode') == 'single':
        controller['current_items'] = list(raw_profile_buckets[0] if raw_profile_buckets else [])
    elif profile_index < len(raw_profile_buckets):
        controller['current_items'] = list(raw_profile_buckets[profile_index])
    controller['completed_steps'] = min(int(controller.get('completed_steps', 0) or 0) + 1, int(controller.get('total_steps', 0) or 0))
    return (raw_profile_buckets, profile_buckets)

def _queue_durable_after_generation_depth(controller, completed_depth):
    phase = str(controller.get('run_phase') or 'calibration_generation')
    if phase == 'calibration_generation':
        controller['run_phase'] = 'calibration_depth_reduction'
        controller['pending_reduction_depth'] = int(completed_depth)
        return
    if phase == 'population_generation':
        calibrated_depth = int(controller.get('calibrated_depth', 2) or 2)
        if int(completed_depth) < calibrated_depth:
            next_depth = int(completed_depth) + 1
            controller['population_generation_depth'] = next_depth
            _reset_generation_cursor(controller, depth=next_depth)
            controller['builder_batch_index'] = 0
            controller['run_phase'] = 'population_generation'
            return
        _transition_to_flat_full_audit(controller)
        controller['run_phase'] = 'flat_full_audit_prepare'

def _normalise_durable_builder_partial_results(controller):
    """Accept saved batches only for their recorded owner and active depth."""
    scope = str(controller.get('run_phase') or 'calibration_generation').replace(
        '_generation', ''
    )
    depth = int(controller.get('group_size', 2) or 2)
    profiles = list(controller.get('profiles', []) or [])

    def belongs_to_profile(payload, profile_index):
        if (
            payload.get('profile_index') != profile_index
            or type(payload.get('profile_index')) is not int
            or payload.get('scope') != scope
            or payload.get('depth') != depth
        ):
            return False
        if 'agent_ref' in payload and payload['agent_ref'] != f'p{profile_index + 1:05d}':
            return False
        if 'agent_id' in payload:
            if not 0 <= profile_index < len(profiles):
                return False
            if payload['agent_id'] != profiles[profile_index].get('id', profile_index):
                return False
        return True

    partial = {}
    raw = controller.get('_durable_builder_batch_results_by_profile')
    if isinstance(raw, dict):
        for raw_profile_index, payloads in raw.items():
            try:
                profile_index = int(raw_profile_index)
            except (TypeError, ValueError):
                raise RuntimeError('Saved Pathway batch has an invalid profile index')
            ordered = [dict(payload or {}) for payload in payloads or []]
            if any(not belongs_to_profile(payload, profile_index) for payload in ordered):
                raise RuntimeError(
                    f'Saved Pathway batch ownership mismatch for profile {profile_index} depth {depth}'
                )
            partial[profile_index] = sorted(
                ordered, key=lambda payload: int(payload.get('batch_index', 0) or 0)
            )
        # This map is authoritative, including when empty. The legacy list is
        # only a compatibility mirror and can still refer to the previous cursor.
        return partial

    legacy = list(controller.get('_durable_builder_batch_results', []) or [])
    profile_index = int(controller.get('profile_index', 0) or 0)
    if legacy and all(belongs_to_profile(payload, profile_index) for payload in legacy):
        partial[profile_index] = [dict(payload) for payload in legacy]
    return partial


def _normalise_incomplete_builder_results(controller):
    """Return saved missing-group progress keyed by source profile index."""
    normalized = {}
    raw = controller.get('builder_incomplete_results_by_profile') or {}
    if not isinstance(raw, dict):
        return normalized
    for raw_index, payload in raw.items():
        try:
            profile_index = int(raw_index)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict):
            normalized[profile_index] = dict(payload)
    return normalized


def _builder_group_key(group):
    return tuple(sorted(
        (str(variable).strip() for variable in group or [] if str(variable).strip()),
        key=lambda variable: (variable.casefold(), variable),
    ))

def _upsert_durable_builder_partial_result(partial, profile_index, artifact_data):
    by_batch = {int(payload.get('batch_index', 0) or 0): dict(payload) for payload in partial.get(profile_index, []) or []}
    by_batch[int(artifact_data.get('batch_index', 0) or 0)] = dict(artifact_data)
    partial[profile_index] = [by_batch[index] for index in sorted(by_batch)]

def _durable_builder_artifact_write(*, scope, depth, profile_index, batch_index, artifact_data):
    return ArtifactWrite(key=f'builder.{scope}.d{depth}.p{profile_index}.b{batch_index}', relative_path=f'generation/{scope}/depth_{depth:02d}/agent_{profile_index:05d}/batch_{batch_index:05d}.json', artifact_type='builder_batch', data=artifact_data)

def _durable_builder_physical_request_artifact(*, scope, depth, manifest):
    first_ref = str((manifest.get('agent_refs') or ['empty'])[0])
    last_ref = str((manifest.get('agent_refs') or ['empty'])[-1])
    sequence = int(manifest.get('physical_request_sequence', 0) or 0)
    request_id = f'{scope}-d{int(depth):02d}-r{sequence:08d}-{first_ref}-{last_ref}'
    data = {**dict(manifest or {}), 'physical_request_id': request_id}
    return ArtifactWrite(
        key=f'builder.request.{scope}.d{depth}.r{sequence:08d}.{first_ref}.{last_ref}',
        relative_path=(
            f'generation/{scope}/depth_{depth:02d}/physical_requests/'
            f'request_{sequence:08d}_{first_ref}_{last_ref}.json'
        ),
        artifact_type='builder_physical_request',
        data=data,
    )

async def _execute_durable_builder_wave_async(jobs, *, depth, batch_index, max_reasonings, request_kwargs):
    """Execute one provider-batch index across a profile wave."""

    async def _execute(job):
        builder = job['builder']
        try:
            execute_async = getattr(builder, 'execute_group_batch_async', None)
            if callable(execute_async):
                result = await execute_async(depth, job['batch_groups'], batch_index=batch_index, max_reasonings_per_group=max_reasonings, request_kwargs=request_kwargs)
            else:
                result = await asyncio.to_thread(builder.execute_group_batch, depth, job['batch_groups'], batch_index=batch_index, max_reasonings_per_group=max_reasonings, request_kwargs=request_kwargs)
            return {**job, 'result': dict(result or {}), 'error': ''}
        except Exception as exc:
            return {**job, 'result': None, 'error': str(exc) or exc.__class__.__name__}
    return await asyncio.gather(*[_execute(job) for job in jobs])

def _execute_durable_builder_wave_sync(jobs, *, depth, batch_index, max_reasonings, request_kwargs):
    results = []
    for job in jobs:
        try:
            result = job['builder'].execute_group_batch(depth, job['batch_groups'], batch_index=batch_index, max_reasonings_per_group=max_reasonings, request_kwargs=request_kwargs)
            results.append({**job, 'result': dict(result or {}), 'error': ''})
        except Exception as exc:
            results.append({**job, 'result': None, 'error': str(exc) or exc.__class__.__name__})
    return results

def _advance_durable_builder_batch_legacy(controller):
    """Execute and checkpoint one concurrent durable provider-batch wave."""
    profiles = controller.get('profiles', []) or []
    generation_indices = _generation_profile_indices(controller)
    start_cursor = max(0, int(controller.get('generation_cursor', 0) or 0))
    if start_cursor >= len(generation_indices):
        _queue_durable_after_generation_depth(controller, int(controller.get('group_size', 2) or 2))
        _commit_durable_controller(controller, phase=controller.get('run_phase'), event_message='Empty durable generation cursor advanced to the next phase')
        return False
    wave_profile_indices = _durable_builder_wave_profile_indices(controller)
    if not wave_profile_indices:
        raise RuntimeError('Durable generation cursor produced an empty builder wave.')
    for profile_index in wave_profile_indices:
        if profile_index < 0 or profile_index >= len(profiles):
            raise RuntimeError(f'Durable generation profile index is out of range: {profile_index}')
    depth = int(controller.get('group_size', 2) or 2)
    selected_groups = _ensure_current_depth_sample(controller)
    descriptor = _pathway_builder_llm_descriptor_memory_pathway_from_controller(controller)
    provider = str(descriptor.get('provider') or '').strip().lower()
    provider_label = provider or 'LLM'
    requested_concurrency = _pathway_builder_requested_concurrency_memory_pathway(controller)
    effective_concurrency = len(wave_profile_indices)
    end_cursor = start_cursor + effective_concurrency
    combination_batch_size = max(1, int(controller.get('pathway_combination_batch_size', DEFAULT_PATHWAY_COMBINATION_BATCH_SIZE) or DEFAULT_PATHWAY_COMBINATION_BATCH_SIZE))
    batch_index = int(controller.get('builder_batch_index', 0) or 0)
    max_reasonings = int(_normalise_algo2_settings(controller.get('algo2_settings', {})).max_reasonings_per_group)
    request_kwargs = _pathway_builder_request_kwargs_memory_pathway(controller)
    scope = str(controller.get('run_phase') or 'calibration_generation').replace('_generation', '')
    partial = _normalise_durable_builder_partial_results(controller)
    planned_by_profile = {}
    builder_by_profile = {}
    preparation_errors = {}
    known_batch_counts = {profile_index: max((int(payload.get('batch_count', 1) or 1) for payload in partial.get(profile_index, []) or [])) for profile_index in wave_profile_indices if partial.get(profile_index)}
    for profile_index in wave_profile_indices:
        committed_indices = {int(payload.get('batch_index', 0) or 0) for payload in partial.get(profile_index, []) or []}
        if batch_index in committed_indices or batch_index >= known_batch_counts.get(profile_index, batch_index + 1):
            continue
        profile = profiles[profile_index]
        try:
            router = LLMrouter(request_timeout=descriptor.get('timeout', 120))
            client = router.bind_provider(descriptor['provider'], descriptor['model'])
            builder = PathwayBuilderAgent(
                profile,
                controller['task'],
                client,
                variable_names=controller.get('sampler_variable_names', []),
            )
            planned_batches = builder.plan_group_batches(depth, selected_groups=selected_groups, combination_batch_size=combination_batch_size)
            planned_by_profile[profile_index] = list(planned_batches or [])
            builder_by_profile[profile_index] = builder
        except Exception as exc:
            preparation_errors[profile_index] = str(exc) or exc.__class__.__name__
    logical_batch_counts = {profile_index: max(1, len(planned_batches)) for profile_index, planned_batches in planned_by_profile.items()}
    for profile_index in wave_profile_indices:
        for payload in partial.get(profile_index, []) or []:
            logical_batch_counts[profile_index] = max(logical_batch_counts.get(profile_index, 1), int(payload.get('batch_count', 1) or 1))
    wave_batch_count = max(logical_batch_counts.values() or [1])
    if batch_index >= wave_batch_count and (not preparation_errors):
        raise ValueError('Builder batch cursor exceeds its deterministic wave plan.')
    agent_ids = [profiles[index].get('id', index) for index in wave_profile_indices]
    committed_this_batch = []
    jobs = []
    local_results = []
    for profile_index in wave_profile_indices:
        existing_indices = {int(payload.get('batch_index', 0) or 0) for payload in partial.get(profile_index, []) or []}
        if batch_index in existing_indices or batch_index >= known_batch_counts.get(profile_index, batch_index + 1):
            committed_this_batch.append(profile_index)
            continue
        if profile_index in preparation_errors:
            continue
        planned_batches = planned_by_profile[profile_index]
        if batch_index >= max(1, len(planned_batches)):
            committed_this_batch.append(profile_index)
            continue
        if not planned_batches:
            local_results.append({'profile_index': profile_index, 'planned_batch_count': 1, 'result': {'batch_index': 0, 'selected_groups': [], 'items': [], 'parse_diagnostic': {'status': 'skipped_no_selected_groups', 'kept_count': 0, 'unparsed': False, 'batch_count': 0, 'unparsed_batch_count': 0}}, 'error': ''})
            continue
        jobs.append({'profile_index': profile_index, 'planned_batch_count': len(planned_batches), 'builder': builder_by_profile[profile_index], 'batch_groups': planned_batches[batch_index]})
    _append_infusion_log(controller, f'{provider_label} durable builder wave started at depth {depth}: agents {start_cursor + 1}-{end_cursor}/{len(generation_indices)}, provider batch {batch_index + 1}/{wave_batch_count}', 'LLM generation', depth=depth, requested_concurrency=requested_concurrency, effective_concurrency=effective_concurrency, wave_agent_ids=agent_ids, wave_start_index=start_cursor, wave_end_index=end_cursor - 1, provider_batch_index=batch_index, provider_batch_count=wave_batch_count, pathway_combination_batch_size=combination_batch_size)
    _set_infusion_progress_snapshot(controller, status_text=f'Depth {depth}, {provider_label} agents {start_cursor + 1}-{end_cursor}/{len(generation_indices)}: provider batch {batch_index + 1}/{wave_batch_count} at effective concurrency {effective_concurrency} (requested {requested_concurrency})', phase='LLM generation', step_label='Concurrent pathway-builder provider wave', depth=depth, requested_concurrency=requested_concurrency, effective_concurrency=effective_concurrency, wave_agent_ids=agent_ids, wave_start_index=start_cursor, wave_end_index=end_cursor - 1, provider_batch_index=batch_index, provider_batch_count=wave_batch_count, completed_agent_ids=[profiles[index].get('id', index) for index in committed_this_batch], pending_agent_ids=[profiles[job['profile_index']].get('id', job['profile_index']) for job in jobs], failed_agent_ids=[profiles[index].get('id', index) for index in preparation_errors], pathway_combination_batch_size=combination_batch_size)
    executed_results = []
    if jobs:
        if provider in ASYNC_PROVIDERS:
            executed_results = asyncio.run(_execute_durable_builder_wave_async(jobs, depth=depth, batch_index=batch_index, max_reasonings=max_reasonings, request_kwargs=request_kwargs))
        else:
            executed_results = _execute_durable_builder_wave_sync(jobs, depth=depth, batch_index=batch_index, max_reasonings=max_reasonings, request_kwargs=request_kwargs)
    artifact_writes = []
    failed_by_profile = dict(preparation_errors)
    successful_indices = list(committed_this_batch)
    for executed in [*local_results, *executed_results]:
        profile_index = int(executed['profile_index'])
        if executed.get('error'):
            failed_by_profile[profile_index] = str(executed['error'])
            continue
        profile = profiles[profile_index]
        artifact_data = {**dict(executed.get('result') or {}), 'batch_index': batch_index, 'scope': scope, 'depth': depth, 'profile_index': profile_index, 'agent_id': profile.get('id', profile_index), 'batch_count': int(executed.get('planned_batch_count', 1) or 1)}
        _upsert_durable_builder_partial_result(partial, profile_index, artifact_data)
        artifact_writes.append(_durable_builder_artifact_write(scope=scope, depth=depth, profile_index=profile_index, batch_index=batch_index, artifact_data=artifact_data))
        successful_indices.append(profile_index)
    controller['_durable_builder_batch_results_by_profile'] = partial
    current_profile_index = int(controller.get('profile_index', 0) or 0)
    controller['_durable_builder_batch_results'] = list(partial.get(current_profile_index, []))
    successful_ids = [profiles[index].get('id', index) for index in successful_indices]
    failed_ids = [profiles[index].get('id', index) for index in failed_by_profile]
    if failed_by_profile:
        error_text = '; '.join((f"{profiles[index].get('id', index)}: {message}" for index, message in failed_by_profile.items()))
        controller['last_profile_error'] = error_text
        _append_infusion_log(controller, 'Durable builder wave stopped after partial failure', 'LLM generation failed', depth=depth, requested_concurrency=requested_concurrency, effective_concurrency=effective_concurrency, wave_agent_ids=agent_ids, provider_batch_index=batch_index, provider_batch_count=wave_batch_count, completed_agent_ids=successful_ids, pending_agent_ids=failed_ids, failed_agent_ids=failed_ids)
        _set_infusion_progress_snapshot(controller, status_text=f'Builder wave failed for {len(failed_ids)} agent(s); {len(successful_ids)} successful batch(es) were preserved', phase='LLM generation failed', step_label='Resume retries failed builder agents', error_text=error_text, depth=depth, requested_concurrency=requested_concurrency, effective_concurrency=effective_concurrency, wave_agent_ids=agent_ids, provider_batch_index=batch_index, provider_batch_count=wave_batch_count, completed_agent_ids=successful_ids, pending_agent_ids=failed_ids, failed_agent_ids=failed_ids)
        restored = _commit_durable_controller(controller, phase=controller.get('run_phase'), artifact_writes=artifact_writes, status=ProjectStatus.FAILED.value, last_error=error_text, event_message=f'Builder wave depth {depth} batch {batch_index + 1}/{wave_batch_count} failed; requested={requested_concurrency}, effective={effective_concurrency}, completed={successful_ids}, pending={failed_ids}, failed={failed_ids}')
        _stop_after_durable_builder_wave_failure(controller, restored=restored, error_text=error_text)
        return True
    pending_after_commit = []
    if batch_index + 1 < wave_batch_count:
        controller['builder_batch_index'] = batch_index + 1
        pending_after_commit = [profiles[index].get('id', index) for index in wave_profile_indices if logical_batch_counts.get(index, 1) > batch_index + 1]
        status_text = f'Provider batch {batch_index + 1}/{wave_batch_count} committed for wave; {len(pending_after_commit)} agent(s) continue to the next batch'
    else:
        for profile_index in wave_profile_indices:
            expected = logical_batch_counts.get(profile_index, 1)
            ordered = list(partial.get(profile_index, []) or [])
            present = {int(payload.get('batch_index', 0) or 0) for payload in ordered}
            missing = [index for index in range(expected) if index not in present]
            if missing:
                raise RuntimeError(f'Builder wave cannot advance; agent {profile_index} is missing provider batches {missing}.')
            new_items, diagnostic = PathwayBuilderAgent.aggregate_group_batch_results(ordered)
            _record_pathway_builder_generation_result_memory_pathway(controller, group_size=depth, profile_index=profile_index, profile=profiles[profile_index], new_items=new_items, parse_diagnostic=diagnostic)
        controller['builder_batch_index'] = 0
        controller['_durable_builder_batch_results_by_profile'] = {}
        controller['_durable_builder_batch_results'] = []
        if _advance_generation_cursor(controller, effective_concurrency):
            next_wave = _durable_builder_wave_profile_indices(controller)
            status_text = f'Wave completed for {effective_concurrency} agent(s); next wave of {len(next_wave)} agent(s) queued'
        else:
            _queue_durable_after_generation_depth(controller, depth)
            status_text = f'All {len(generation_indices)} agents completed depth {depth}; the next durable phase is queued'
    _append_infusion_log(controller, status_text, 'Builder wave committed', depth=depth, requested_concurrency=requested_concurrency, effective_concurrency=effective_concurrency, wave_agent_ids=agent_ids, provider_batch_index=batch_index, provider_batch_count=wave_batch_count, completed_agent_ids=successful_ids, pending_agent_ids=pending_after_commit, failed_agent_ids=[])
    _set_infusion_progress_snapshot(controller, status_text=status_text, phase='Builder wave committed', step_label='Preparing next durable builder step', depth=depth, requested_concurrency=requested_concurrency, effective_concurrency=effective_concurrency, wave_agent_ids=agent_ids, provider_batch_index=batch_index, provider_batch_count=wave_batch_count, completed_agent_ids=successful_ids, pending_agent_ids=pending_after_commit, failed_agent_ids=[])
    _commit_durable_controller(controller, phase=controller.get('run_phase'), artifact_writes=artifact_writes, event_message=f'Builder wave depth {depth} batch {batch_index + 1}/{wave_batch_count} committed; requested={requested_concurrency}, effective={effective_concurrency}, agents={agent_ids}, completed={successful_ids}, pending={pending_after_commit}, failed=[]')
    return False

def _whole_agent_generation_jobs(
    controller,
    *,
    depth,
    selected_groups,
    descriptor,
    partial,
):
    """Build pending whole-agent jobs in stable source order."""
    profiles = list(controller.get('profiles', []) or [])
    indices = _generation_profile_indices(controller)
    cursor = max(0, int(controller.get('generation_cursor', 0) or 0))
    scope = str(controller.get('run_phase') or 'calibration_generation').replace(
        '_generation', ''
    )
    incomplete = _normalise_incomplete_builder_results(controller)
    jobs = []
    for profile_index in indices[cursor:]:
        if partial.get(profile_index):
            continue
        profile = profiles[profile_index]
        agent_ref = f'p{profile_index + 1:05d}'
        saved = dict(incomplete.get(profile_index) or {})
        if (
            str(saved.get('scope') or '') != scope
            or int(saved.get('depth', 0) or 0) != int(depth)
            or str(saved.get('agent_ref') or '') != agent_ref
        ):
            saved = {}
        accepted_items = list(saved.get('items', []) or [])
        covered = {
            _builder_group_key(
                [item.get('source_var'), item.get('target_var')]
                if item.get('kind') == 'edge'
                else item.get('variables', [])
            )
            for item in accepted_items if isinstance(item, dict)
        }
        missing_groups = [
            group for group in selected_groups
            if _builder_group_key(group) not in covered
        ]
        router = LLMrouter(request_timeout=descriptor.get('timeout', 120))
        client = router.bind_provider(descriptor['provider'], descriptor['model'])
        builder = PathwayBuilderAgent(
            profile,
            controller['task'],
            client,
            variable_names=controller.get('sampler_variable_names', []),
            agent_ref=agent_ref,
        )
        request_payload = build_pathway_agent_request(
            profile,
            agent_ref,
            missing_groups,
            depth,
            controller.get('sampler_variable_names', []),
        )
        jobs.append({
            'profile_index': profile_index,
            'planned_batch_count': 1,
            'builder': builder,
            'selected_groups': list(missing_groups),
            'all_selected_groups': list(selected_groups),
            'accepted_items': accepted_items,
            'request_payload': request_payload,
        })
    return jobs

def _pack_whole_agent_generation_jobs(jobs, *, model_name):
    jobs_by_ref = {
        str(job['request_payload']['agent_ref']): job for job in jobs or []
    }
    payload_packs = pack_pathway_agent_requests(
        [job['request_payload'] for job in jobs or []],
        model_name=model_name,
        token_cap=PATHWAY_TEXT_MERGE_TOKEN_CAP,
    )
    packs = []
    for index, payload_pack in enumerate(payload_packs):
        refs = [
            str(request['agent_ref'])
            for request in payload_pack.get('agent_requests', [])
        ]
        packs.append({
            **dict(payload_pack),
            'physical_request_index': index,
            'agent_refs': refs,
            'jobs': [jobs_by_ref[agent_ref] for agent_ref in refs],
        })
    return packs

async def _execute_durable_physical_packs_async(
    packs,
    *,
    depth,
    max_reasonings,
    request_kwargs,
    request_observer=None,
    order_id=None,
):
    async def _execute(pack):
        client = pack['jobs'][0]['builder'].provider_client
        observation = (
            request_observer.observe(client, {
                'role': 'Pathway generation',
                'order_id': order_id,
                'depth': depth,
                'profiles': list(pack.get('agent_refs') or []),
                'batch': int(pack.get('physical_request_sequence', 0) or 0) + 1,
            })
            if request_observer is not None else nullcontext(client)
        )
        with observation as observed_client:
            pack['jobs'][0]['builder'].provider_client = observed_client
            try:
                outcomes, attempts = await execute_pathway_agent_pack_async(
                    pack['jobs'],
                    group_size=depth,
                    max_reasonings_per_group=max_reasonings,
                    request_kwargs=request_kwargs,
                )
            finally:
                pack['jobs'][0]['builder'].provider_client = client
        return {**pack, 'outcomes': outcomes, 'attempt_diagnostics': attempts}
    return await asyncio.gather(*[_execute(pack) for pack in packs])

def _execute_durable_physical_packs_sync(
    packs,
    *,
    depth,
    max_reasonings,
    request_kwargs,
    request_observer=None,
    order_id=None,
):
    def _execute(pack):
        client = pack['jobs'][0]['builder'].provider_client
        observation = (
            request_observer.observe(client, {
                'role': 'Pathway generation',
                'order_id': order_id,
                'depth': depth,
                'profiles': list(pack.get('agent_refs') or []),
                'batch': int(pack.get('physical_request_sequence', 0) or 0) + 1,
            })
            if request_observer is not None else nullcontext(client)
        )
        with observation as observed_client:
            pack['jobs'][0]['builder'].provider_client = observed_client
            try:
                outcomes, attempts = execute_pathway_agent_pack(
                    pack['jobs'],
                    group_size=depth,
                    max_reasonings_per_group=max_reasonings,
                    request_kwargs=request_kwargs,
                )
            finally:
                pack['jobs'][0]['builder'].provider_client = client
        return {**pack, 'outcomes': outcomes, 'attempt_diagnostics': attempts}
    if len(packs) <= 1:
        return [_execute(pack) for pack in packs]
    with ThreadPoolExecutor(max_workers=len(packs)) as executor:
        futures = [executor.submit(_execute, pack) for pack in packs]
        return [future.result() for future in futures]

def _advance_durable_builder_batch(controller):
    """Execute token-packed physical calls made from whole-agent depth requests."""
    profiles = list(controller.get('profiles', []) or [])
    generation_indices = _generation_profile_indices(controller)
    start_cursor = max(0, int(controller.get('generation_cursor', 0) or 0))
    if start_cursor >= len(generation_indices):
        _queue_durable_after_generation_depth(
            controller,
            int(controller.get('group_size', 2) or 2),
        )
        _commit_durable_controller(
            controller,
            phase=controller.get('run_phase'),
            event_message='Empty whole-agent generation cursor advanced',
        )
        return False

    depth = int(controller.get('group_size', 2) or 2)
    selected_groups = _ensure_current_depth_sample(controller)
    descriptor = _pathway_builder_llm_descriptor_memory_pathway_from_controller(
        controller
    )
    provider = str(descriptor.get('provider') or '').strip().lower()
    provider_label = provider or 'LLM'
    requested_concurrency = _pathway_builder_requested_concurrency_memory_pathway(
        controller
    )
    max_reasonings = int(
        _normalise_algo2_settings(
            controller.get('algo2_settings', {})
        ).max_reasonings_per_group
    )
    request_kwargs = _pathway_builder_request_kwargs_memory_pathway(controller)
    scope = str(
        controller.get('run_phase') or 'calibration_generation'
    ).replace('_generation', '')
    partial = _normalise_durable_builder_partial_results(controller)
    incomplete = _normalise_incomplete_builder_results(controller)

    try:
        jobs = _whole_agent_generation_jobs(
            controller,
            depth=depth,
            selected_groups=selected_groups,
            descriptor=descriptor,
            partial=partial,
        )
        planned_packs = _pack_whole_agent_generation_jobs(
            jobs,
            model_name=str(descriptor.get('model') or ''),
        )
    except Exception as exc:
        error_text = str(exc) or exc.__class__.__name__
        restored = _commit_durable_controller(
            controller,
            phase=controller.get('run_phase'),
            status=ProjectStatus.FAILED.value,
            last_error=error_text,
            event_message='Whole-agent pathway request planning failed',
        )
        _stop_after_durable_builder_wave_failure(
            controller,
            restored=restored,
            error_text=error_text,
        )
        return True

    if not planned_packs:
        raise RuntimeError('Whole-agent pathway planner produced no pending requests.')
    executing_packs = planned_packs[:requested_concurrency]
    sequence_start = int(
        controller.get('builder_physical_request_sequence', 0) or 0
    )
    for offset, pack in enumerate(executing_packs):
        pack['physical_request_sequence'] = sequence_start + offset
    executing_refs = [
        agent_ref
        for pack in executing_packs
        for agent_ref in pack['agent_refs']
    ]
    _append_infusion_log(
        controller,
        f'{provider_label} whole-agent pathway calls started at depth {depth}: '
        f'{len(executing_packs)} physical request(s), '
        f'{len(executing_refs)} agent(s)',
        'LLM generation',
        depth=depth,
        physical_request_count=len(executing_packs),
        pending_physical_request_count=len(planned_packs),
        requested_concurrency=requested_concurrency,
        pathway_text_merge_token_cap=PATHWAY_TEXT_MERGE_TOKEN_CAP,
        agent_refs=executing_refs,
    )
    _set_infusion_progress_snapshot(
        controller,
        status_text=(
            f'Depth {depth}: {len(executing_refs)} agent(s) in '
            f'{len(executing_packs)} packed {provider_label} request(s)'
        ),
        phase='LLM generation',
        step_label='Whole-agent pathway request merging',
        depth=depth,
        physical_request_count=len(executing_packs),
        pending_physical_request_count=len(planned_packs),
        requested_concurrency=requested_concurrency,
        pathway_text_merge_token_cap=PATHWAY_TEXT_MERGE_TOKEN_CAP,
        pending_agent_refs=executing_refs,
    )

    if provider in ASYNC_PROVIDERS:
        executed_packs = asyncio.run(_execute_durable_physical_packs_async(
            executing_packs,
            depth=depth,
            max_reasonings=max_reasonings,
            request_kwargs=request_kwargs,
            request_observer=_execution_context(controller).request_observer,
            order_id=controller.get('pathway_order_id'),
        ))
    else:
        executed_packs = _execute_durable_physical_packs_sync(
            executing_packs,
            depth=depth,
            max_reasonings=max_reasonings,
            request_kwargs=request_kwargs,
            request_observer=_execution_context(controller).request_observer,
            order_id=controller.get('pathway_order_id'),
        )

    artifact_writes = []
    failed_by_profile = {}
    successful_indices = []
    for executed_pack in executed_packs:
        outcome_statuses = []
        for outcome in executed_pack.get('outcomes', []) or []:
            profile_index = int(outcome['profile_index'])
            agent_ref = str(outcome['request_payload']['agent_ref'])
            if outcome.get('error'):
                failed_by_profile[profile_index] = str(outcome['error'])
                partial_result = dict(outcome.get('partial_result') or {})
                if partial_result:
                    incomplete[profile_index] = {
                        'scope': scope,
                        'depth': depth,
                        'profile_index': profile_index,
                        'agent_ref': agent_ref,
                        'selected_groups': list(partial_result.get('selected_groups', []) or []),
                        'items': list(partial_result.get('items', []) or []),
                        'parse_diagnostic': dict(partial_result.get('parse_diagnostic', {}) or {}),
                    }
                outcome_statuses.append({
                    'agent_ref': agent_ref,
                    'status': 'failed',
                    'error': str(outcome['error']),
                    'partial_result': partial_result or None,
                })
                continue
            profile = profiles[profile_index]
            artifact_data = {
                **dict(outcome.get('result') or {}),
                'batch_index': 0,
                'scope': scope,
                'depth': depth,
                'profile_index': profile_index,
                'agent_id': profile.get('id', profile_index),
                'agent_ref': agent_ref,
                'batch_count': 1,
                'physical_request_agent_refs': list(executed_pack['agent_refs']),
                'physical_request_pathway_text_token_count': int(
                    executed_pack.get('pathway_text_token_count', 0) or 0
                ),
            }
            _upsert_durable_builder_partial_result(
                partial,
                profile_index,
                artifact_data,
            )
            artifact_writes.append(_durable_builder_artifact_write(
                scope=scope,
                depth=depth,
                profile_index=profile_index,
                batch_index=0,
                artifact_data=artifact_data,
            ))
            successful_indices.append(profile_index)
            incomplete.pop(profile_index, None)
            outcome_statuses.append({
                'agent_ref': agent_ref,
                'status': 'completed',
            })
        manifest = {
            'schema_version': 'pathway_builder_physical_request.v1',
            'scope': scope,
            'depth': depth,
            'agent_refs': list(executed_pack['agent_refs']),
            'profile_indices': [
                int(job['profile_index']) for job in executed_pack['jobs']
            ],
            'physical_request_sequence': int(
                executed_pack.get('physical_request_sequence', 0) or 0
            ),
            'pathway_text_merge_token_cap': PATHWAY_TEXT_MERGE_TOKEN_CAP,
            'pathway_text_token_count': int(
                executed_pack.get('pathway_text_token_count', 0) or 0
            ),
            'per_agent_token_counts': list(
                executed_pack.get('per_agent_token_counts', []) or []
            ),
            'tokenizer': pathway_tokenizer_metadata(
                str(descriptor.get('model') or '')
            ),
            'standalone_over_cap': bool(
                executed_pack.get('standalone_over_cap', False)
            ),
            'attempt_diagnostics': list(
                executed_pack.get('attempt_diagnostics', []) or []
            ),
            'outcomes': outcome_statuses,
        }
        artifact_writes.append(_durable_builder_physical_request_artifact(
            scope=scope,
            depth=depth,
            manifest=manifest,
        ))

    controller['builder_physical_request_sequence'] = (
        sequence_start + len(executed_packs)
    )

    controller['_durable_builder_batch_results_by_profile'] = partial
    controller['builder_incomplete_results_by_profile'] = incomplete
    current_profile_index = int(controller.get('profile_index', 0) or 0)
    controller['_durable_builder_batch_results'] = list(
        partial.get(current_profile_index, [])
    )

    if failed_by_profile:
        error_text = '; '.join(
            f"{profiles[index].get('id', index)}: {message}"
            for index, message in failed_by_profile.items()
        )
        controller['last_profile_error'] = error_text
        _set_infusion_progress_snapshot(
            controller,
            status_text=(
                f'Packed pathway calls preserved {len(successful_indices)} '
                f'agent(s); {len(failed_by_profile)} require resume'
            ),
            phase='LLM generation failed',
            step_label='Resume retries for missing pathway groups',
            error_text=error_text,
            depth=depth,
            completed_agent_refs=[
                f'p{index + 1:05d}' for index in successful_indices
            ],
            failed_agent_refs=[
                f'p{index + 1:05d}' for index in failed_by_profile
            ],
        )
        restored = _commit_durable_controller(
            controller,
            phase=controller.get('run_phase'),
            artifact_writes=artifact_writes,
            status=ProjectStatus.FAILED.value,
            last_error=error_text,
            event_message='Packed pathway request saved partial groups for resume',
        )
        _stop_after_durable_builder_wave_failure(
            controller,
            restored=restored,
            error_text=error_text,
        )
        return True

    next_cursor = start_cursor
    while next_cursor < len(generation_indices):
        profile_index = generation_indices[next_cursor]
        if not partial.get(profile_index):
            break
        next_cursor += 1
    controller['generation_cursor'] = next_cursor
    if next_cursor < len(generation_indices):
        controller['profile_index'] = generation_indices[next_cursor]
        controller['_durable_builder_batch_results'] = list(
            partial.get(controller['profile_index'], [])
        )
        status_text = (
            f'Committed {len(successful_indices)} whole-agent result(s); '
            f'{len(generation_indices) - next_cursor} agent(s) remain at depth {depth}'
        )
    else:
        for profile_index in generation_indices:
            ordered = list(partial.get(profile_index, []) or [])
            if len(ordered) != 1:
                raise RuntimeError(
                    f'Whole-agent generation is missing agent {profile_index} at depth {depth}.'
                )
            new_items, diagnostic = PathwayBuilderAgent.aggregate_group_batch_results(
                ordered
            )
            _record_pathway_builder_generation_result_memory_pathway(
                controller,
                group_size=depth,
                profile_index=profile_index,
                profile=profiles[profile_index],
                new_items=new_items,
                parse_diagnostic=diagnostic,
            )
        controller['builder_batch_index'] = 0
        controller['_durable_builder_batch_results_by_profile'] = {}
        controller['_durable_builder_batch_results'] = []
        _queue_durable_after_generation_depth(controller, depth)
        status_text = (
            f'All {len(generation_indices)} agents completed depth {depth}; '
            'the next durable phase is queued'
        )

    _append_infusion_log(
        controller,
        status_text,
        'Whole-agent pathway requests committed',
        depth=depth,
        physical_request_count=len(executed_packs),
        completed_agent_refs=[f'p{index + 1:05d}' for index in successful_indices],
    )
    _set_infusion_progress_snapshot(
        controller,
        status_text=status_text,
        phase='Whole-agent pathway requests committed',
        step_label='Preparing next durable pathway step',
        depth=depth,
        completed_agent_refs=[f'p{index + 1:05d}' for index in successful_indices],
    )
    _commit_durable_controller(
        controller,
        phase=controller.get('run_phase'),
        artifact_writes=artifact_writes,
        event_message=status_text,
    )
    return False

def _advance_durable_depth_reduction(controller):
    """Run the bounded calibration reduction after generation is durable."""
    depth = int(controller.get('pending_reduction_depth', 0) or 0)
    if depth <= 0:
        raise ValueError('Durable depth reduction has no pending depth.')
    permission = _record_depth_permission(controller, depth)
    payload = dict((controller.get('algo2_results_by_depth') or {}).get(depth) or {})
    retained_records = [records_to_dicts(records) for records in controller.get('retained_records_by_profile_index', []) or []]
    artifact = ArtifactWrite(key=f'reduction.d{depth}', relative_path=f'reduction/depth_{depth:02d}.json', artifact_type='depth_reduction', data={'depth': depth, 'algo2_payload': payload, 'permission': permission, 'items_by_profile_index': list(controller.get('items_by_profile_index', []) or []), 'retained_records_by_profile_index': retained_records})
    controller.pop('pending_reduction_depth', None)
    if permission.get('can_continue', False):
        _reset_generation_cursor(controller, depth=depth + 1)
        controller['builder_batch_index'] = 0
        controller['run_phase'] = 'calibration_generation'
    else:
        controller['calibrated_depth'] = depth
        controller['calibration_stop_reason'] = str(permission.get('reason', '') or '')
        population_indices = list(controller.get('population_profile_indices', []) or [])
        controller['total_steps'] = max(1, int(controller.get('completed_steps', 0) or 0) + len(population_indices) * max(1, depth - 1) + len(controller.get('profiles', []) or []))
        if population_indices:
            controller['run_phase'] = 'population_generation'
            controller['generation_profile_indices'] = population_indices
            controller['population_generation_depth'] = 2
            _reset_generation_cursor(controller, depth=2)
            controller['builder_batch_index'] = 0
        else:
            _transition_to_flat_full_audit(controller)
            controller['run_phase'] = 'flat_full_audit_prepare'
    _commit_durable_controller(controller, phase=controller.get('run_phase'), artifact_writes=[artifact], event_message=f'Calibration depth {depth} reduction committed')
    return False

def _durable_audit_settings(controller):
    from pre_simulation.pathway_builder.algorithms.algo_2_redundancy import _flat_full_audit_effective_settings
    return _flat_full_audit_effective_settings(_normalise_algo2_settings(controller.get('algo2_settings', {})))

def _durable_audit_artifact_entries(controller, artifact_type, profile_index=None):
    if not controller.get('durable_project_id'):
        return []
    project_id = str(controller['durable_project_id'])
    run_id = str(controller.get('durable_run_id') or '')
    cache = controller.setdefault('_durable_audit_runtime_cache', {})
    if cache.get('project_id') != project_id or cache.get('run_id') != run_id:
        cache.clear()
        cache.update({'project_id': project_id, 'run_id': run_id, 'artifacts_by_type': {}})
    artifacts_by_type = cache.setdefault('artifacts_by_type', {})
    if artifact_type not in artifacts_by_type:
        repository = _durable_repository(controller)
        restored = cache.get('restored')
        if restored is None:
            restored = repository.restore(project_id)
            cache['restored'] = restored
        payloads = []
        for key, reference in _artifact_references_by_type(restored, artifact_type):
            data = dict(repository.load_artifact_data(restored.checkpoint.project_id, restored.checkpoint.run_id, reference, expected_type=artifact_type) or {})
            payloads.append((key, data))
        artifacts_by_type[artifact_type] = sorted(payloads, key=lambda item: (int(item[1].get('profile_index', 0) or 0), int(item[1].get('batch_index', 0) or 0), item[0]))
    payloads = artifacts_by_type[artifact_type]
    if profile_index is None:
        return list(payloads)
    return [(key, data) for key, data in payloads if int(data.get('profile_index', -1) if data.get('profile_index') is not None else -1) == int(profile_index)]

def _durable_audit_artifacts(controller, artifact_type, profile_index=None):
    return [data for _key, data in _durable_audit_artifact_entries(controller, artifact_type, profile_index)]

def _audit_artifact_entries_for_selection(controller, artifact_type, profile_index=None):
    if controller.get('durable_project_id'):
        return _durable_audit_artifact_entries(controller, artifact_type, profile_index)
    return [(f'{artifact_type}.legacy.{index}', artifact) for index, artifact in enumerate(_durable_audit_artifacts(controller, artifact_type, profile_index))]

def _audit_profile_manifest(controller, profile_index):
    profiles = list(controller.get('profiles', []) or [])
    raw_buckets = _ensure_controller_raw_profile_buckets(controller)
    profile_index = int(profile_index)
    profile = profiles[profile_index]
    cache = controller.setdefault('_audit_input_manifest_runtime_cache', {})
    profile_key = str(profile_index)
    manifest = cache.get(profile_key)
    if manifest is None:
        persisted = dict((controller.get('audit_input_manifests_by_profile') or {}).get(profile_key, {}) or {})
        if int(persisted.get('audit_input_contract_version', 0) or 0) == AUDIT_INPUT_CONTRACT_VERSION and str(persisted.get('audit_input_digest') or ''):
            manifest = persisted
    if manifest is None:
        manifest = flat_full_audit_manifest(agent_id=profile.get('id', profile_index), raw_items=list(raw_buckets[profile_index]), settings=_durable_audit_settings(controller))
        controller.setdefault('audit_input_manifests_by_profile', {})[profile_key] = manifest
    cache[profile_key] = manifest
    controller.setdefault('audit_input_digests_by_profile', {})[profile_key] = str(manifest.get('audit_input_digest') or '')
    return manifest

def _mark_audit_artifacts_superseded(controller, artifact_keys):
    superseded = set(controller.get('audit_superseded_artifact_keys', []) or [])
    superseded.update((str(key) for key in artifact_keys if str(key or '')))
    controller['audit_superseded_artifact_keys'] = sorted(superseded)

def _validate_qwen_batch_lineage(controller, profile_index, entries, manifest):
    expected_total = int(manifest.get('eligible_pair_count', 0) or 0)
    cursor = 0
    scores = []
    for _key, batch in entries:
        pair_start = int(batch.get('pair_start', -1) or 0)
        pair_end = int(batch.get('pair_end', -1) or 0)
        pair_total = int(batch.get('pair_total', -1) or 0)
        batch_scores = list(batch.get('scores', []) or [])
        if pair_start != cursor or pair_end < pair_start or pair_end - pair_start != len(batch_scores) or (pair_total != expected_total) or (pair_end > expected_total):
            return (False, 0, [], {})
        scores.extend(batch_scores)
        cursor = pair_end
    profiles = list(controller.get('profiles', []) or [])
    raw_buckets = _ensure_controller_raw_profile_buckets(controller)
    profile = profiles[int(profile_index)]
    diagnostics = flat_full_audit_score_compatibility(agent_id=profile.get('id', profile_index), raw_items=list(raw_buckets[int(profile_index)]), pair_score_payloads=scores, settings=_durable_audit_settings(controller), allow_partial=cursor < expected_total)
    return (bool(diagnostics.get('compatible', False)), cursor, scores, diagnostics)

def _active_qwen_batch_entries(controller, profile_index):
    profile_index = int(profile_index)
    selection_cache = controller.setdefault('_audit_qwen_selection_runtime_cache', {})
    profile_key = str(profile_index)
    if profile_key in selection_cache:
        cached_entries, cached_manifest = selection_cache[profile_key]
        return (list(cached_entries), dict(cached_manifest))
    entries = _audit_artifact_entries_for_selection(controller, 'audit_qwen_batch', profile_index)
    manifest = _audit_profile_manifest(controller, profile_index)
    active_digest = str(manifest.get('audit_input_digest') or '')
    source_by_profile = controller.setdefault('audit_qwen_source_by_profile', {})
    if not entries:
        source_by_profile[profile_key] = 'missing'
        selection_cache[profile_key] = ([], manifest)
        return ([], manifest)
    model = _durable_audit_settings(controller).bi_encoder_model_name
    digest_entries = [
        entry for entry in entries
        if active_digest and entry[1].get('audit_input_digest') == active_digest
        and (model != OPENROUTER_OPENAI_EMBEDDING_MODEL or entry[1].get('embedding_model') == model)
    ]
    candidate_entries = digest_entries
    if not candidate_entries and model != OPENROUTER_OPENAI_EMBEDDING_MODEL:
        candidate_entries = [entry for entry in entries if not str(entry[1].get('audit_input_digest') or '')]
    candidate_keys = [str(key) for key, _data in candidate_entries]
    persisted_validation = dict((controller.get('audit_validated_qwen_lineages_by_profile') or {}).get(profile_key, {}) or {})
    validation_is_current = bool(candidate_entries) and str(persisted_validation.get('audit_input_digest') or '') == active_digest and list(persisted_validation.get('artifact_keys', []) or []) == candidate_keys and bool(persisted_validation.get('compatible', False))
    if validation_is_current:
        compatible = True
        diagnostics = dict(persisted_validation.get('diagnostics', {}) or {})
    else:
        compatible, _cursor, _scores, diagnostics = _validate_qwen_batch_lineage(controller, profile_index, candidate_entries, manifest) if candidate_entries else (False, 0, [], {})
    if compatible:
        source_by_profile[profile_key] = 'digest' if digest_entries else 'legacy'
        _mark_audit_artifacts_superseded(controller, [key for key, _data in entries if (key, _data) not in candidate_entries])
        controller.setdefault('audit_input_diagnostics_by_profile', {})[profile_key] = diagnostics
        controller.setdefault('audit_validated_qwen_lineages_by_profile', {})[profile_key] = {'audit_input_digest': active_digest, 'artifact_keys': candidate_keys, 'compatible': True, 'diagnostics': diagnostics}
        selection_cache[profile_key] = (candidate_entries, manifest)
        return (candidate_entries, manifest)
    source_by_profile[profile_key] = 'incompatible'
    controller.setdefault('audit_input_diagnostics_by_profile', {})[profile_key] = diagnostics
    _mark_audit_artifacts_superseded(controller, [key for key, _data in entries])
    selection_cache[profile_key] = ([], manifest)
    return ([], manifest)

def _durable_qwen_score_payloads(controller, profile_index):
    scores = []
    entries, _manifest = _active_qwen_batch_entries(controller, profile_index)
    for _key, batch in entries:
        scores.extend(list(batch.get('scores', []) or []))
    return scores

def _classifier_set_semantic_identity(payload):
    payload = dict(payload or {})
    return {'set_id': str(payload.get('set_id') or ''), 'set_index': int(payload.get('set_index', 0) or 0), 'profile_index': int(payload.get('profile_index', 0) or 0), 'agent_id': str(payload.get('agent_id') or ''), 'items': [{'item_id': str(item.get('item_id') or ''), 'sentence': str(item.get('sentence') or '')} for item in payload.get('items', []) or []], 'owned_pairs': [{'pair_key': str(edge.get('pair_key') or ''), 'left_id': str(edge.get('left_id') or ''), 'right_id': str(edge.get('right_id') or ''), 'score_position': int(edge.get('score_position', 0) or 0)} for edge in payload.get('owned_pairs', []) or []]}

def _legacy_classifier_manifest_is_compatible(controller, profile_index, artifact_key, artifact):
    cache = controller.setdefault('_legacy_classifier_manifest_runtime_cache', {})
    cache_key = f'{int(profile_index)}:{artifact_key}'
    if cache_key in cache:
        return bool(cache[cache_key])
    active_digest = str(_audit_profile_manifest(controller, profile_index).get('audit_input_digest') or '')
    persisted = dict((controller.get('audit_validated_legacy_classifier_manifests') or {}).get(cache_key, {}) or {})
    if str(persisted.get('audit_input_digest') or '') == active_digest and bool(persisted.get('compatible', False)):
        cache[cache_key] = True
        return True
    profiles = list(controller.get('profiles', []) or [])
    profile = profiles[int(profile_index)]
    qwen_scores = _durable_qwen_score_payloads(controller, profile_index)
    expected_sets = build_bounded_classifier_sets(qwen_scores, settings=_durable_audit_settings(controller), profile_index=int(profile_index), agent_id=profile.get('id', profile_index), max_items=CLASSIFIER_SET_MAX_ITEMS)
    actual_identity = [_classifier_set_semantic_identity(payload) for payload in artifact.get('sets', []) or []]
    expected_identity = [_classifier_set_semantic_identity(payload) for payload in expected_sets]
    compatible = actual_identity == expected_identity
    cache[cache_key] = bool(compatible)
    controller.setdefault('audit_validated_legacy_classifier_manifests', {})[cache_key] = {'audit_input_digest': active_digest, 'compatible': bool(compatible)}
    return bool(compatible)

def _durable_classifier_manifest_profile_indices(controller):
    if not controller.get('durable_project_id'):
        return {int(artifact.get('profile_index', 0) or 0) for artifact in _durable_audit_artifacts(controller, 'audit_classifier_set_manifest') if int(artifact.get('classifier_contract_version', 0) or 0) in COMPATIBLE_CLASSIFIER_CONTRACT_VERSIONS}
    active_profiles = set()
    for artifact_key, artifact in _audit_artifact_entries_for_selection(controller, 'audit_classifier_set_manifest'):
        artifact_version = int(artifact.get('classifier_contract_version', 0) or 0)
        if artifact_version not in COMPATIBLE_CLASSIFIER_CONTRACT_VERSIONS:
            continue
        profile_index = int(artifact.get('profile_index', 0) or 0)
        manifest = _audit_profile_manifest(controller, profile_index)
        active_digest = str(manifest.get('audit_input_digest') or '')
        artifact_digest = str(artifact.get('audit_input_digest') or '')
        _active_qwen_batch_entries(controller, profile_index)
        qwen_source = str((controller.get('audit_qwen_source_by_profile') or {}).get(str(profile_index), 'missing'))
        if artifact_digest and artifact_digest == active_digest or (not artifact_digest and qwen_source == 'legacy' and _legacy_classifier_manifest_is_compatible(controller, profile_index, artifact_key, artifact)):
            active_profiles.add(profile_index)
        else:
            _mark_audit_artifacts_superseded(controller, [artifact_key])
    return active_profiles

def _durable_classifier_set_manifests(controller, profile_index=None):
    manifests_by_id = {}
    qwen_sources = {}
    for artifact_key, artifact in _audit_artifact_entries_for_selection(controller, 'audit_classifier_set_manifest', profile_index):
        artifact_version = int(artifact.get('classifier_contract_version', 0) or 0)
        if artifact_version not in COMPATIBLE_CLASSIFIER_CONTRACT_VERSIONS:
            continue
        artifact_profile_index = int(artifact.get('profile_index', 0) or 0)
        artifact_digest = str(artifact.get('audit_input_digest') or '')
        if controller.get('profiles') and (not artifact_digest):
            _active_qwen_batch_entries(controller, artifact_profile_index)
            artifact_qwen_source = str((controller.get('audit_qwen_source_by_profile') or {}).get(str(artifact_profile_index), 'missing'))
            if artifact_qwen_source != 'legacy' or not _legacy_classifier_manifest_is_compatible(controller, artifact_profile_index, artifact_key, artifact):
                _mark_audit_artifacts_superseded(controller, [artifact_key])
                continue
        for payload in artifact.get('sets', []) or []:
            payload = dict(payload or {})
            payload_profile_index = int(payload.get('profile_index', artifact.get('profile_index', 0)) or 0)
            if controller.get('profiles'):
                active_digest = str(_audit_profile_manifest(controller, payload_profile_index).get('audit_input_digest') or '')
                payload_digest = str(payload.get('audit_input_digest') or artifact.get('audit_input_digest') or '')
                if payload_profile_index not in qwen_sources:
                    _active_qwen_batch_entries(controller, payload_profile_index)
                    qwen_sources[payload_profile_index] = str((controller.get('audit_qwen_source_by_profile') or {}).get(str(payload_profile_index), 'missing'))
                if payload_digest and payload_digest != active_digest or (not payload_digest and qwen_sources[payload_profile_index] != 'legacy'):
                    _mark_audit_artifacts_superseded(controller, [artifact_key])
                    continue
            set_id = str(payload.get('set_id') or '')
            if not set_id:
                continue
            payload_version = int(payload.get('classifier_contract_version', artifact_version) or 0)
            previous = manifests_by_id.get(set_id)
            previous_version = int(dict(previous or {}).get('classifier_contract_version', 0) or 0)
            if previous is None or payload_version > previous_version:
                manifests_by_id[set_id] = payload
    return sorted(manifests_by_id.values(), key=lambda payload: (int(payload.get('profile_index', 0) or 0), int(payload.get('set_index', 0) or 0), str(payload.get('set_id') or '')))

def _durable_classifier_set_results(controller, profile_index=None):
    results_by_id = {}
    qwen_sources = {}
    active_manifests = _durable_classifier_set_manifests(controller, profile_index) if profile_index is not None else _durable_classifier_set_manifests(controller)
    active_manifest_set_ids = {str(payload.get('set_id') or '') for payload in active_manifests}
    for artifact_key, artifact in _audit_artifact_entries_for_selection(controller, 'audit_classifier_set_batch'):
        artifact_version = int(artifact.get('classifier_contract_version', 0) or 0)
        if artifact_version not in COMPATIBLE_CLASSIFIER_CONTRACT_VERSIONS:
            continue
        for payload in artifact.get('set_results', []) or []:
            payload = dict(payload or {})
            payload_profile_index = payload.get('profile_index', -1)
            if payload_profile_index is None:
                payload_profile_index = -1
            if profile_index is not None and int(payload_profile_index) != int(profile_index):
                continue
            payload_profile_index = int(payload_profile_index)
            if controller.get('profiles'):
                active_digest = str(_audit_profile_manifest(controller, payload_profile_index).get('audit_input_digest') or '')
                payload_digest = str(payload.get('audit_input_digest') or artifact.get('audit_input_digest') or '')
                if payload_profile_index not in qwen_sources:
                    _active_qwen_batch_entries(controller, payload_profile_index)
                    qwen_sources[payload_profile_index] = str((controller.get('audit_qwen_source_by_profile') or {}).get(str(payload_profile_index), 'missing'))
                if payload_digest and payload_digest != active_digest or (not payload_digest and qwen_sources[payload_profile_index] != 'legacy'):
                    controller.setdefault('audit_superseded_result_profiles', [])
                    superseded_profiles = set(controller.get('audit_superseded_result_profiles', []) or [])
                    superseded_profiles.add(payload_profile_index)
                    controller['audit_superseded_result_profiles'] = sorted(superseded_profiles)
                    continue
            set_id = str(payload.get('set_id') or '')
            if not set_id or set_id not in active_manifest_set_ids:
                continue
            payload_version = int(payload.get('classifier_contract_version', artifact_version) or 0)
            previous = results_by_id.get(set_id)
            previous_version = int(dict(previous or {}).get('classifier_contract_version', 0) or 0)
            if previous is None or payload_version > previous_version:
                results_by_id[set_id] = payload
    return sorted(results_by_id.values(), key=lambda payload: (int(payload.get('profile_index', 0) or 0), int(payload.get('set_index', 0) or 0), str(payload.get('set_id') or '')))

def _classifier_v2_workload(controller):
    settings = _durable_audit_settings(controller)
    comparison_sets = [] if settings.population_qwen_only else _durable_classifier_set_manifests(controller)
    result_set_ids = set() if settings.population_qwen_only else {str(payload.get('set_id') or '') for payload in _durable_classifier_set_results(controller)}
    pending_sets = [payload for payload in comparison_sets if str(payload.get('set_id') or '') not in result_set_ids]
    batch_size = max(1, int(settings.llm_prompt_batch_size or 1))
    descriptor = {} if settings.population_qwen_only else _algo2_llm_descriptor_memory_pathway_from_controller(controller)
    concurrency = max(1, int(descriptor.get('concurrent_requests', 1) or 1))
    set_metrics = classifier_set_manifest_metrics(comparison_sets)
    projected_requests = ceil(len(pending_sets) / batch_size) if pending_sets else 0
    input_manifests = [_audit_profile_manifest(controller, profile_index) for profile_index in range(len(controller.get('profiles', []) or []))]
    return {**set_metrics, 'completed_classifier_set_count': len(comparison_sets) - len(pending_sets), 'pending_classifier_set_count': len(pending_sets), 'record_count': sum((int(payload.get('raw_record_count', 0) or 0) for payload in input_manifests)), 'structural_pair_count': sum((int(payload.get('eligible_pair_count', 0) or 0) for payload in input_manifests)), 'threshold_candidate_count': int(set_metrics.get('classifier_owned_pair_count', 0) or 0), 'projected_classifier_requests': projected_requests, 'classifier_sets_per_request': batch_size, 'classifier_concurrency': concurrency, 'projected_concurrent_waves': ceil(projected_requests / concurrency) if projected_requests else 0, 'confirmation_threshold': CLASSIFIER_CONFIRMATION_REQUEST_THRESHOLD}

def _qwen_resume_cursor(controller, profile_index, pair_total):
    entries, current_manifest = _active_qwen_batch_entries(controller, profile_index)
    batches = [batch for _key, batch in entries]
    pair_total = int(pair_total if pair_total is not None else current_manifest.get('eligible_pair_count', 0) or 0)
    pair_end = max([int(batch.get('pair_end', 0) or 0) for batch in batches] or [0])
    batch_index = max([int(-1 if batch.get('batch_index') is None else batch.get('batch_index')) for batch in batches] or [-1]) + 1
    return (pair_end, max(0, batch_index))

def _durable_audit_incompatible_profiles(controller):
    incompatible = []
    for profile_index in range(len(controller.get('profiles', []) or [])):
        entries = _durable_audit_artifact_entries(controller, 'audit_qwen_batch', profile_index)
        if not entries:
            manifest = _audit_profile_manifest(controller, profile_index)
            if int(manifest.get('eligible_pair_count', 0) or 0) > 0:
                incompatible.append(profile_index)
            continue
        _active_qwen_batch_entries(controller, profile_index)
        source = str((controller.get('audit_qwen_source_by_profile') or {}).get(str(profile_index), 'missing'))
        if source == 'incompatible':
            incompatible.append(profile_index)
    return incompatible

def _queue_targeted_audit_repair(controller):
    incompatible = _durable_audit_incompatible_profiles(controller)
    if not incompatible:
        return False
    _durable_classifier_set_manifests(controller)
    active_results = _durable_classifier_set_results(controller)
    invalid_set = set(incompatible)
    flat_results = dict(controller.get('flat_results_by_profile_index', {}) or {})
    for profile_index in invalid_set:
        flat_results.pop(profile_index, None)
        flat_results.pop(str(profile_index), None)
    controller.update({'audit_repair_profile_indices': sorted(invalid_set), 'audit_agent_index': min(invalid_set), 'audit_pair_cursor': 0, 'audit_qwen_batch_index': 0, 'audit_classifier_set_cursor': len(active_results), 'classifier_workload_confirmed': False, 'flat_results_by_profile_index': flat_results, 'run_phase': 'flat_full_audit_prepare'})
    _set_infusion_progress_snapshot(controller, status_text=f"Repairing incompatible final-audit input for profile {', '.join((str(index) for index in sorted(invalid_set)))}", phase='Audit repair', step_label='Superseded stale embedding and classifier lineage', agent_index=min(invalid_set))
    _commit_durable_controller(controller, phase='flat_full_audit_prepare', event_message=f'Queued targeted final-audit repair for profile indices {sorted(invalid_set)}; compatible profile artifacts were retained')
    return True

def _release_embedding_scorer(controller):
    scorer = controller.pop('_algo2_scorer', None)
    close = getattr(scorer, 'close', None)
    if callable(close):
        close()


def _advance_durable_audit_prepare(controller):
    profiles = list(controller.get('profiles', []) or [])
    raw_buckets = _ensure_controller_raw_profile_buckets(controller)
    settings = _durable_audit_settings(controller)
    if str(settings.encoder_backend or '').strip() == 'lexical_fallback':
        raise RuntimeError('Final flat full audit requires a semantic encoder; lexical fallback is disabled.')
    descriptor = {} if settings.population_qwen_only else _algo2_llm_descriptor_memory_pathway_from_controller(controller)
    if not settings.population_qwen_only and (not descriptor.get('provider') or not descriptor.get('model')):
        raise RuntimeError('Final flat full audit requires a locked Redundancy Adjudicator LLM.')
    manifests_by_profile = {}
    for profile_index, profile in enumerate(profiles):
        manifest = _audit_profile_manifest(controller, profile_index)
        manifests_by_profile[profile_index] = manifest
        pair_total = int(manifest.get('eligible_pair_count', 0) or 0)
        pair_cursor, batch_index = _qwen_resume_cursor(controller, profile_index, pair_total)
        if pair_cursor < pair_total:
            controller['audit_agent_index'] = profile_index
            controller['audit_pair_cursor'] = pair_cursor
            controller['audit_qwen_batch_index'] = batch_index
            controller['audit_agent_manifest'] = manifest
            controller['run_phase'] = 'flat_full_audit_qwen'
            _set_infusion_progress_snapshot(controller, status_text=f'Similarity review for agent {profile_index + 1}/{len(profiles)}: {pair_cursor}/{pair_total} pair rows', phase='Embedding scoring', step_label='Preparing bounded agent-local embedding batch', agent_index=profile_index, agent_id=profile.get('id', profile_index), processed_comparison_rows=pair_cursor, comparison_rows_total=pair_total, comparison_row_unit='pair rows')
            _commit_durable_controller(controller, phase='flat_full_audit_qwen', event_message=f"Prepared Embedding scoring for agent {profile.get('id', profile_index)} at pair {pair_cursor}")
            return False
    # Every profile has durable scores now. A later targeted repair creates
    # a new scorer on demand without retaining worker threads or vectors.
    if settings.bi_encoder_model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL:
        _release_embedding_scorer(controller)
    if settings.population_qwen_only:
        controller['classifier_workload_summary'] = _classifier_v2_workload(controller)
        controller['audit_agent_index'] = 0
        _set_infusion_progress_snapshot(controller, status_text='Embedding scoring complete; applying population threshold elimination', phase='Audit elimination', step_label='Embedding-only population elimination')
        _commit_durable_controller(controller, phase='flat_full_audit_elimination', event_message='Embedding-only population audit skips LLM adjudication')
        return False
    existing_profiles = _durable_classifier_manifest_profile_indices(controller) | {int(payload.get('profile_index', 0) or 0) for payload in _durable_classifier_set_manifests(controller)}
    artifact_writes = []
    for profile_index, profile in enumerate(profiles):
        if profile_index in existing_profiles:
            continue
        qwen_scores = _durable_qwen_score_payloads(controller, profile_index)
        qwen_manifest = manifests_by_profile[profile_index]
        comparison_sets = build_bounded_classifier_sets(qwen_scores, settings=settings, profile_index=profile_index, agent_id=profile.get('id', profile_index), audit_input_digest=str(qwen_manifest.get('audit_input_digest') or ''), max_items=CLASSIFIER_SET_MAX_ITEMS)
        set_metrics = classifier_set_manifest_metrics(comparison_sets)
        digest = str(qwen_manifest.get('audit_input_digest') or '')
        digest_tag = digest[:16]
        artifact_writes.append(ArtifactWrite(key=f'audit.classifier_v3.manifest.p{profile_index}.a{digest_tag}', relative_path=f'audit/agent_{profile_index:05d}/classifier_v3_manifest_a{digest_tag}.json', artifact_type='audit_classifier_set_manifest', data={'classifier_contract_version': CLASSIFIER_CONTRACT_VERSION, 'audit_input_contract_version': AUDIT_INPUT_CONTRACT_VERSION, 'audit_input_digest': digest, 'profile_index': profile_index, 'agent_id': profile.get('id', profile_index), 'raw_record_count': int(qwen_manifest.get('raw_record_count', 0) or 0), 'structural_pair_count': int(qwen_manifest.get('eligible_pair_count', 0) or 0), 'threshold_candidate_count': int(set_metrics.get('classifier_owned_pair_count', 0) or 0), 'set_metrics': set_metrics, 'sets': comparison_sets}))
    if artifact_writes:
        _set_infusion_progress_snapshot(controller, status_text='Committing exact sparse comparison-set manifests', phase='Classifier preflight', step_label='Building capped deterministic comparison sets', processed_comparison_rows=0, comparison_rows_total=sum((len(write.data.get('sets', []) or []) for write in artifact_writes)), comparison_row_unit='comparison sets')
        _commit_durable_controller(controller, phase='flat_full_audit_prepare', artifact_writes=artifact_writes, event_message=f'Committed {len(artifact_writes)} exact classifier set manifests')
        return False
    workload = _classifier_v2_workload(controller)
    controller['classifier_workload_summary'] = workload
    projected_requests = int(workload.get('projected_classifier_requests', 0) or 0)
    if projected_requests > CLASSIFIER_CONFIRMATION_REQUEST_THRESHOLD and not bool(controller.get('classifier_workload_confirmed', False)):
        controller['run_phase'] = 'flat_full_audit_confirmation'
        _set_infusion_progress_snapshot(controller, status_text=f'Classifier workload confirmation required: {projected_requests} projected requests', phase='Classifier confirmation', step_label='Exact comparison-set workload is waiting for confirmation', processed_comparison_rows=0, comparison_rows_total=workload.get('classifier_set_count', 0), comparison_row_unit='comparison sets')
        _commit_durable_controller(controller, phase='flat_full_audit_confirmation', status=ProjectStatus.INTERRUPTED.value, event_message=f'Paused for confirmation before {projected_requests} classifier requests')
        return True
    controller['audit_classifier_set_cursor'] = int(workload.get('completed_classifier_set_count', 0) or 0)
    existing_classifier_batches = _durable_audit_artifacts(controller, 'audit_classifier_set_batch')
    controller['audit_global_classifier_batch_index'] = max(int(controller.get('audit_global_classifier_batch_index', 0) or 0), max([int(item.get('batch_index', 0) or 0) for item in existing_classifier_batches] or [0]))
    controller['run_phase'] = 'flat_full_audit_classifier'
    _commit_durable_controller(controller, phase='flat_full_audit_classifier', event_message=f"Classifier preflight complete: {workload.get('classifier_set_count', 0)} sets in {projected_requests} requests")
    return False

def _local_qwen_unique_text_limit(settings):
    provider = normalise_embedding_provider(getattr(settings, 'bi_encoder_provider', LOCAL_EMBEDDING_PROVIDER))
    default_batch_size = DEFAULT_OPENROUTER_BI_ENCODER_BATCH_SIZE if provider == OPENROUTER_EMBEDDING_PROVIDER else DEFAULT_LOCAL_BI_ENCODER_BATCH_SIZE
    return max(1, int(settings.bi_encoder_batch_size or default_batch_size))

def _is_local_embedding_oom(exc):
    text = str(exc or '').lower()
    return any((marker in text for marker in ('out of memory', 'cannot allocate memory', 'mps backend out of memory', 'cuda out of memory')))

def _advance_durable_audit_qwen(controller):
    profiles = list(controller.get('profiles', []) or [])
    profile_index = int(controller.get('audit_agent_index', 0) or 0)
    profile = profiles[profile_index]
    raw_buckets = _ensure_controller_raw_profile_buckets(controller)
    settings = _durable_audit_settings(controller)
    scorer = controller.get('_algo2_scorer')
    if scorer is None:
        scorer = _get_algo2_scorer(settings)
        controller['_algo2_scorer'] = scorer
    pair_start = int(controller.get('audit_pair_cursor', 0) or 0)
    batch_index = int(controller.get('audit_qwen_batch_index', 0) or 0)
    text_limit = _local_qwen_unique_text_limit(settings)
    provider = normalise_embedding_provider(settings.bi_encoder_provider)
    while True:
        try:
            batch = score_flat_full_audit_batch(agent_id=profile.get('id', profile_index), raw_items=list(raw_buckets[profile_index]), settings=replace(settings, bi_encoder_batch_size=text_limit), scorer=scorer, pair_start=pair_start, maximum_unique_texts=text_limit * settings.bi_encoder_parallel_requests)
            break
        except Exception as exc:
            if provider != LOCAL_EMBEDDING_PROVIDER or text_limit <= 1 or (not _is_local_embedding_oom(exc)):
                raise
            text_limit = max(1, text_limit // 2)
    batch.update({'profile_index': profile_index, 'agent_id': profile.get('id', profile_index), 'batch_index': batch_index, 'maximum_unique_texts': text_limit * settings.bi_encoder_parallel_requests,
                  'embedding_provider': provider, 'embedding_model': settings.bi_encoder_model_name,
                  'embedding_batch_size': text_limit, 'embedding_parallel_requests': settings.bi_encoder_parallel_requests})
    digest = str(batch.get('audit_input_digest') or '')
    digest_tag = digest[:16]
    pair_end = int(batch.get('pair_end', pair_start) or pair_start)
    pair_total = int(batch.get('pair_total', 0) or 0)
    controller['audit_pair_cursor'] = pair_end
    controller['audit_qwen_batch_index'] = batch_index + 1
    if pair_end >= pair_total:
        controller['audit_agent_index'] = profile_index + 1
        controller['run_phase'] = 'flat_full_audit_prepare'
    _set_infusion_progress_snapshot(controller, status_text=f'Similarity review for agent {profile_index + 1}/{len(profiles)}: {pair_end}/{pair_total} pair rows', phase='Embedding scoring', step_label='Agent-local text and embedding comparison batch committed', agent_index=profile_index, agent_id=profile.get('id', profile_index), provider_batch_index=batch_index, processed_comparison_rows=pair_end, comparison_rows_total=pair_total, comparison_row_unit='pair rows')
    artifact = ArtifactWrite(key=f'audit.qwen.p{profile_index}.a{digest_tag}.b{batch_index}', relative_path=f'audit/agent_{profile_index:05d}/qwen_a{digest_tag}_batch_{batch_index:08d}.json', artifact_type='audit_qwen_batch', data=batch)
    _commit_durable_controller(controller, phase=controller['run_phase'], artifact_writes=[artifact], event_message=f"Embedding batch {batch_index + 1} committed for agent {profile.get('id', profile_index)} ({pair_end}/{pair_total} pairs)")
    return False

def _advance_durable_audit_classifier(controller):
    """Commit one concurrent durable wave of sparse duplicate-group requests."""
    settings = _durable_audit_settings(controller)
    comparison_sets = _durable_classifier_set_manifests(controller)
    completed_set_ids = {str(payload.get('set_id') or '') for payload in _durable_classifier_set_results(controller)}
    pending_sets = [payload for payload in comparison_sets if str(payload.get('set_id') or '') not in completed_set_ids]
    completed_count = len(comparison_sets) - len(pending_sets)
    controller['audit_classifier_set_cursor'] = completed_count
    if not pending_sets:
        controller['audit_agent_index'] = 0
        controller['run_phase'] = 'flat_full_audit_elimination'
        _commit_durable_controller(controller, phase='flat_full_audit_elimination', event_message='Global sparse classifier adjudication is complete')
        return False
    batch_size = max(1, int(settings.llm_prompt_batch_size or 1))
    descriptor = _algo2_llm_descriptor_memory_pathway_from_controller(controller)
    concurrency = max(1, int(descriptor.get('concurrent_requests', 1) or 1))
    next_batch_index = int(controller.get('audit_global_classifier_batch_index', 0) or 0) + 1
    indexed_batches = []
    pending_cursor = 0
    for wave_position in range(concurrency):
        if pending_cursor >= len(pending_sets):
            break
        batch = pending_sets[pending_cursor:pending_cursor + batch_size]
        indexed_batches.append((next_batch_index + wave_position, batch))
        pending_cursor += len(batch)
    adjudicator = _build_algo2_pair_adjudicator(
        settings,
        descriptor,
        concurrent_requests=concurrency,
        request_observer=_execution_context(controller).request_observer,
        preview_metadata={
            'order_id': controller.get('pathway_order_id'),
            'depth': controller.get('calibrated_depth'),
            'profiles': ['population'],
        },
    )
    wave_results = adjudicator.adjudicate_set_batches(indexed_batches)
    if len(wave_results) != len(indexed_batches):
        raise RuntimeError('Classifier wave returned an incomplete batch list.')
    telemetry = _classifier_telemetry(adjudicator)
    telemetry_by_batch = {int(payload.get('batch_index', 0) or 0): payload for payload in telemetry.get('classifier_batches', []) or []}
    artifact_writes = []
    batch_start_cursor = completed_count
    for (global_batch_index, request_sets), set_results in zip(indexed_batches, wave_results):
        batch_end_cursor = batch_start_cursor + len(request_sets)
        request_telemetry = telemetry_by_batch.get(global_batch_index, {})
        payload = {'classifier_contract_version': CLASSIFIER_CONTRACT_VERSION, 'audit_input_contract_version': AUDIT_INPUT_CONTRACT_VERSION, 'audit_input_digests': sorted({str(item.get('audit_input_digest') or '') for item in request_sets if str(item.get('audit_input_digest') or '')}), 'global_batch_id': f'classifier-v3-batch-{global_batch_index:08d}', 'batch_index': global_batch_index, 'set_start': batch_start_cursor, 'set_end': batch_end_cursor, 'set_total': len(comparison_sets), 'set_ids': [str(item.get('set_id') or '') for item in request_sets], 'set_results': list(set_results or []), 'request_metadata': {'request_id': request_telemetry.get('request_id'), 'batch_index': global_batch_index, 'set_count': len(request_sets), 'attempt_sizes': list(request_telemetry.get('attempt_sizes', []) or []), 'concurrent_wave_size': len(indexed_batches)}, 'telemetry': {'classifier_request_count': 1, 'classifier_batch_sizes': [len(request_sets)], 'classifier_http_attempt_count': len(request_telemetry.get('attempt_sizes', []) or []), 'classifier_attempt_sizes': list(request_telemetry.get('attempt_sizes', []) or []), 'classifier_batches': [dict(request_telemetry or {})]}}
        artifact_writes.append(ArtifactWrite(key=f'audit.classifier_v3.b{global_batch_index}', relative_path=f'audit/classifier_v3/batch_{global_batch_index:08d}.json', artifact_type='audit_classifier_set_batch', data=payload))
        batch_start_cursor = batch_end_cursor
    set_cursor = completed_count + pending_cursor
    controller['audit_classifier_set_cursor'] = set_cursor
    controller['audit_global_classifier_batch_index'] = indexed_batches[-1][0]
    if pending_cursor >= len(pending_sets):
        controller['audit_agent_index'] = 0
        controller['run_phase'] = 'flat_full_audit_elimination'
    completed_requests = int(controller['audit_global_classifier_batch_index'] or 0)
    projected_requests = int((controller.get('classifier_workload_summary') or {}).get('projected_classifier_requests', ceil(len(comparison_sets) / batch_size) if comparison_sets else 0) or 0)
    _set_infusion_progress_snapshot(controller, status_text=f'Classifier sets {set_cursor}/{len(comparison_sets)}; requests {completed_requests}/{projected_requests}', phase='Classifier adjudication', step_label=f'Classifier requests {completed_requests}/{projected_requests}; committed durable wave of {len(indexed_batches)}', provider_batch_index=completed_requests, processed_comparison_rows=set_cursor, comparison_rows_total=len(comparison_sets), comparison_row_unit='comparison sets')
    _commit_durable_controller(controller, phase=controller['run_phase'], artifact_writes=artifact_writes, event_message=f'Classifier request batches {indexed_batches[0][0]}-{indexed_batches[-1][0]} committed ({set_cursor}/{len(comparison_sets)} sets)')
    return False

def _flat_result_payload(result):
    return {'agent_id': result.agent_id, 'metrics': dict(result.metrics), 'raw_records': records_to_dicts(result.raw_records), 'retained_records': records_to_dicts(result.retained_records), 'removed_records': records_to_dicts(result.removed_records), 'pair_scores': pair_scores_to_dicts(result.pair_scores)}

def _advance_durable_audit_elimination(controller):
    profiles = list(controller.get('profiles', []) or [])
    profile_index = int(controller.get('audit_agent_index', 0) or 0)
    profile = profiles[profile_index]
    raw_buckets = _ensure_controller_raw_profile_buckets(controller)
    retained_buckets = _ensure_controller_profile_buckets(controller)
    settings = _durable_audit_settings(controller)
    qwen_scores = _durable_qwen_score_payloads(controller, profile_index)
    classifier_set_results = [] if settings.population_qwen_only else _durable_classifier_set_results(controller, profile_index)
    final_scores = restore_flat_classifier_set_scores(qwen_scores, classifier_set_results, settings=settings)
    result = finalize_flat_full_audit_batches(agent_id=profile.get('id', profile_index), profile_index=profile_index, raw_items=list(raw_buckets[profile_index]), pair_score_payloads=final_scores, settings=settings)
    manifest = _audit_profile_manifest(controller, profile_index)
    digest = str(manifest.get('audit_input_digest') or '')
    digest_tag = digest[:16]
    result_payload = _flat_result_payload(result)
    retained_buckets[profile_index] = list(result.retained_items)
    controller.setdefault('flat_results_by_profile_index', {})[profile_index] = result_payload
    controller['completed_steps'] = min(int(controller.get('completed_steps', 0) or 0) + 1, int(controller.get('total_steps', 1) or 1))
    artifact = ArtifactWrite(key=f'audit.result.p{profile_index}.a{digest_tag}', relative_path=f'audit/agent_{profile_index:05d}/result_a{digest_tag}.json', artifact_type='audit_agent_result', data={'audit_input_contract_version': AUDIT_INPUT_CONTRACT_VERSION, 'audit_input_digest': digest, 'profile_index': profile_index, 'agent_id': result.agent_id, 'result_payload': result_payload, 'retained_items': list(result.retained_items)})
    controller['audit_agent_index'] = profile_index + 1
    controller['run_phase'] = 'flat_full_audit_elimination' if profile_index + 1 < len(profiles) else 'flat_full_audit_aggregate'
    _set_infusion_progress_snapshot(controller, status_text=f'Final audit completed for {profile_index + 1}/{len(profiles)} agents', phase='Audit elimination', step_label='Agent result committed', agent_index=profile_index, agent_id=result.agent_id, completed_agent_count=profile_index + 1, agent_count=len(profiles), metrics=dict(result.metrics))
    _commit_durable_controller(controller, phase=controller['run_phase'], artifact_writes=[artifact], event_message=f"Audit result committed for agent {result.agent_id}: {result.metrics.get('retained_count', 0)}/{result.metrics.get('raw_count', 0)} retained")
    return False

def _flat_result_from_payload(payload):
    payload = dict(payload or {})
    return FlatRedundancyResult(agent_id=str(payload.get('agent_id') or ''), raw_records=records_from_dicts(payload.get('raw_records', []) or []), retained_records=records_from_dicts(payload.get('retained_records', []) or []), removed_records=records_from_dicts(payload.get('removed_records', []) or []), pair_scores=pair_scores_from_dicts(payload.get('pair_scores', []) or []), retained_items=[], metrics=dict(payload.get('metrics', {}) or {}))

def _durable_active_audit_agent_results(controller):
    active_by_profile = {}
    for artifact_key, artifact in _durable_audit_artifact_entries(controller, 'audit_agent_result'):
        profile_index = int(artifact.get('profile_index', 0) or 0)
        manifest = _audit_profile_manifest(controller, profile_index)
        active_digest = str(manifest.get('audit_input_digest') or '')
        artifact_digest = str(artifact.get('audit_input_digest') or '')
        compatible = artifact_digest == active_digest if artifact_digest else False
        if not artifact_digest:
            profiles = list(controller.get('profiles', []) or [])
            raw_buckets = _ensure_controller_raw_profile_buckets(controller)
            result_payload = dict(artifact.get('result_payload', {}) or {})
            diagnostics = flat_full_audit_score_compatibility(agent_id=profiles[profile_index].get('id', profile_index), raw_items=list(raw_buckets[profile_index]), pair_score_payloads=list(result_payload.get('pair_scores', []) or []), settings=_durable_audit_settings(controller), allow_partial=False)
            compatible = bool(diagnostics.get('compatible', False))
        if not compatible:
            _mark_audit_artifacts_superseded(controller, [artifact_key])
            continue
        previous = active_by_profile.get(profile_index)
        if previous is None or (artifact_digest and (not previous[0])):
            active_by_profile[profile_index] = (artifact_digest, artifact)
    return [active_by_profile[index][1] for index in sorted(active_by_profile)]

def _advance_durable_audit_aggregate(controller):
    agent_artifacts = _durable_active_audit_agent_results(controller)
    expected_agent_count = len(controller.get('profiles', []) or [])
    if len(agent_artifacts) != expected_agent_count:
        raise RuntimeError(f'Final-audit aggregate is missing active agent results: found {len(agent_artifacts)} of {expected_agent_count}.')
    agent_payloads = [dict(item.get('result_payload', {}) or {}) for item in agent_artifacts]
    results = [_flat_result_from_payload(payload) for payload in agent_payloads]
    active_result_set_ids = {str(payload.get('set_id') or '') for payload in _durable_classifier_set_results(controller)}
    classifier_batches = [artifact for artifact in _durable_audit_artifacts(controller, 'audit_classifier_set_batch') if any((str(payload.get('set_id') or '') in active_result_set_ids for payload in artifact.get('set_results', []) or []))]
    telemetry = {'classifier_request_count': sum((int((item.get('telemetry') or {}).get('classifier_request_count', 0) or 0) for item in classifier_batches)), 'classifier_batch_sizes': [size for item in classifier_batches for size in (item.get('telemetry') or {}).get('classifier_batch_sizes', [])], 'classifier_http_attempt_count': sum((int((item.get('telemetry') or {}).get('classifier_http_attempt_count', 0) or 0) for item in classifier_batches)), 'classifier_attempt_sizes': [size for item in classifier_batches for size in (item.get('telemetry') or {}).get('classifier_attempt_sizes', [])], 'classifier_batches': [batch for item in classifier_batches for batch in (item.get('telemetry') or {}).get('classifier_batches', [])]}
    attempted = sum(telemetry['classifier_batch_sizes'])
    capacity = len(telemetry['classifier_batch_sizes']) * max(1, int(_durable_audit_settings(controller).llm_prompt_batch_size or 1))
    telemetry['classifier_batch_fill_rate'] = attempted / capacity if capacity else 0.0
    aggregate = aggregate_flat_metrics(results, classifier_telemetry=telemetry)
    workload = dict(controller.get('classifier_workload_summary') or _classifier_v2_workload(controller))
    aggregate.update({'classifier_contract_version': CLASSIFIER_CONTRACT_VERSION, 'classifier_set_count': int(workload.get('classifier_set_count', 0) or 0), 'classifier_owned_pair_count': int(workload.get('classifier_owned_pair_count', 0) or 0), 'classifier_set_max_items': int(workload.get('classifier_set_max_items', 0) or 0), 'classifier_set_mean_items': float(workload.get('classifier_set_mean_items', 0.0) or 0.0), 'projected_classifier_requests': int(workload.get('projected_classifier_requests', 0) or 0), 'projected_concurrent_waves': int(workload.get('projected_concurrent_waves', 0) or 0)})
    final_payload = {'scope': 'final_flat_full_audit', 'classifier_contract_version': CLASSIFIER_CONTRACT_VERSION, 'settings': _algo2_settings_to_payload(_durable_audit_settings(controller)), 'aggregate_metrics': aggregate, 'agents': agent_payloads, 'classifier_telemetry': telemetry, 'classifier_workload': workload}
    controller['flat_aggregate_metrics'] = aggregate
    controller['final_flat_full_audit'] = final_payload
    controller['run_phase'] = 'saving'
    _set_infusion_progress_snapshot(controller, status_text='Final flat full audit complete; outputs queued', phase='Flat full audit', step_label='Aggregate audit checkpoint committed', metrics=aggregate)
    _commit_durable_controller(controller, phase='saving', artifact_writes=[ArtifactWrite(key='audit.aggregate', relative_path='audit/aggregate.json', artifact_type='audit_aggregate', data=final_payload)], event_message='Final flat full-audit aggregate committed')
    return False


def start_pathway_order_controller(
    context: PathwayExecutionContext,
    *,
    project_id: str,
    profiles: list[dict[str, Any]],
    task: str,
    var_depth: int,
    pathway_builder_llm_descriptor: dict[str, Any],
    sample_budget: int,
    pathway_combination_batch_size: int,
    algo2_settings: dict[str, Any],
    algo2_llm_descriptor: dict[str, Any] | None,
    llm_task_descriptors: dict[str, Any],
    calibration_fraction: float,
    source_run_id: str | None,
    source_grounding_manifest: dict[str, Any] | None,
    pathway_batch_id: str,
    pathway_order_id: str,
    pathway_order_agent_type: str,
    sampler_variable_names: list[str],
    sampler_schema_fingerprint: str,
) -> dict[str, Any]:
    """Create checkpoint zero and attach one order to the unchanged controller."""
    controller = _new_infusion_controller(
        'batch',
        profiles,
        task,
        var_depth,
        pathway_builder_llm_descriptor,
        sample_budget=sample_budget,
        pathway_combination_batch_size=pathway_combination_batch_size,
        algo2_settings=algo2_settings,
        algo2_llm_descriptor_memory_pathway=algo2_llm_descriptor,
        llm_task_descriptors_memory_pathway=llm_task_descriptors,
        calibration_fraction=calibration_fraction,
        sampler_variable_names=sampler_variable_names,
        sampler_schema_fingerprint=sampler_schema_fingerprint,
        runtime_values={
            'run_profile': profiles[0] if profiles else {},
            'infusion_input_run_id': source_run_id,
            'infusion_input_manifest': source_grounding_manifest,
        },
    )
    attach_execution_context(controller, context)
    controller.update({
        'durable_project_id': str(project_id),
        'durable_run_id': None,
        'builder_batch_index': 0,
        '_durable_builder_batch_results': [],
        '_durable_builder_batch_results_by_profile': {},
    })
    _append_infusion_log(
        controller,
        'Run queued',
        'Queued',
        depth=controller.get('group_size'),
        agent_count=len(controller.get('profiles', []) or []),
    )
    _set_infusion_progress_snapshot(
        controller,
        status_text='Preparing first durable pathway-builder batch',
        phase='Queued',
        step_label='Preparing pathway-builder batch',
        depth=controller.get('group_size'),
        agent_count=len(controller.get('calibration_profile_indices', []) or []),
    )
    frozen_input = {
        'profiles': [dict(profile) for profile in profiles or []],
        'task': str(task or ''),
        'mode': 'batch',
        'var_depth': int(var_depth),
        'sample_budget': int(sample_budget),
        'pathway_combination_batch_size': int(pathway_combination_batch_size),
        'pathway_text_merge_token_cap': PATHWAY_TEXT_MERGE_TOKEN_CAP,
        'algo2_settings': dict(controller.get('algo2_settings') or {}),
        'classifier_contract_version': CLASSIFIER_CONTRACT_VERSION,
        'llm_task_descriptors_memory_pathway': dict(
            controller.get('llm_task_descriptors_memory_pathway') or {}
        ),
        'calibration_fraction': float(calibration_fraction),
        'source_run_id': controller.get('source_run_id'),
        'source_grounding_manifest': controller.get('source_grounding_manifest'),
        'sampler_variable_names': list(controller.get('sampler_variable_names') or []),
        'sampler_schema_fingerprint': controller.get('sampler_schema_fingerprint'),
    }
    restored = context.repository.start_run(
        str(project_id),
        frozen_input=frozen_input,
        controller=_serialise_durable_controller(controller),
        cursor=_durable_cursor_payload(controller),
        progress=dict(controller.get('_progress_snapshot') or {}),
    )
    controller.update({
        'durable_run_id': restored.checkpoint.run_id,
        'pathway_batch_run_id': str(pathway_batch_id),
        'pathway_order_id': str(pathway_order_id),
        'pathway_order_agent_type': str(pathway_order_agent_type),
        'suppress_canonical_publish': True,
    })
    _commit_durable_controller(
        controller,
        phase=controller.get('run_phase', 'calibration_generation'),
        event_message=(
            f'Attached child run to Pathway order {pathway_order_id} '
            f'for type {pathway_order_agent_type}'
        ),
    )
    return controller


def restore_pathway_order_controller(
    context: PathwayExecutionContext,
    *,
    project_id: str,
    resume: bool = False,
) -> dict[str, Any]:
    """Hydrate the latest committed domain checkpoint for a new worker."""
    restored = (
        context.repository.resume(str(project_id))
        if resume
        else context.repository.restore(str(project_id))
    )
    return _hydrate_durable_controller(
        restored,
        context.repository,
        context=context,
    )


def apply_pathway_order_resume_llm_overrides(
    controller: dict[str, Any],
    resume_overrides: Mapping[str, Any],
) -> bool:
    """Commit task-specific resume settings before another provider call."""
    if (
        resume_overrides.get('schema_version') != 'pathway_resume_override.v1'
        or resume_overrides.get('command') != 'resume_override'
    ):
        raise ValueError('Invalid Pathway resume override envelope')
    tasks = resume_overrides.get('llm_task_request_kwargs')
    if not isinstance(tasks, Mapping):
        raise ValueError('Invalid Pathway resume override tasks')
    similarity_kwargs = tasks.get('redundancy_adjudicator')
    if not isinstance(similarity_kwargs, Mapping) or set(similarity_kwargs) != {
        'max_tokens'
    }:
        raise ValueError('Invalid similarity-review resume override')
    descriptor = _algo2_llm_descriptor_memory_pathway_from_controller(controller)
    max_tokens = validate_resume_max_tokens(similarity_kwargs.get('max_tokens'), descriptor)
    request_kwargs = dict(descriptor.get('request_kwargs') or {})
    if request_kwargs.get('max_tokens') == max_tokens:
        return False
    request_kwargs['max_tokens'] = max_tokens
    descriptor['request_kwargs'] = request_kwargs
    controller['algo2_llm_descriptor_memory_pathway'] = dict(descriptor)
    task_descriptors = dict(
        controller.get('llm_task_descriptors_memory_pathway') or {}
    )
    task_descriptors['redundancy_adjudicator'] = dict(descriptor)
    controller['llm_task_descriptors_memory_pathway'] = task_descriptors
    _commit_durable_controller(
        controller,
        event_message=(
            'Applied Pathway similarity-review resume override: '
            f'max_tokens={max_tokens}'
        ),
    )
    return True


def interrupt_pathway_order_controller(
    context: PathwayExecutionContext,
    controller: dict[str, Any],
    *,
    message: str,
) -> dict[str, Any]:
    restored = context.repository.interrupt(
        str(controller['durable_project_id']),
        str(message),
    )
    return _hydrate_durable_controller(
        restored,
        context.repository,
        context=context,
    )


def confirm_pathway_order_classifier_workload(
    context: PathwayExecutionContext,
    *,
    project_id: str,
) -> dict[str, Any]:
    """Apply the original confirmation transition to the durable checkpoint."""
    restored = context.repository.resume(str(project_id))
    controller = _hydrate_durable_controller(
        restored,
        context.repository,
        context=context,
    )
    if str(controller.get('run_phase') or '') != 'flat_full_audit_confirmation':
        raise RuntimeError(
            'The active checkpoint is not waiting for classifier confirmation.'
        )
    controller['classifier_contract_version'] = CLASSIFIER_CONTRACT_VERSION
    controller['classifier_workload_confirmed'] = True
    controller['audit_classifier_set_cursor'] = int(
        controller.get('audit_classifier_set_cursor', 0) or 0
    )
    controller['run_phase'] = 'flat_full_audit_classifier'
    _commit_durable_controller(
        controller,
        phase='flat_full_audit_classifier',
        event_message='Explicit classifier workload confirmation recorded',
    )
    return controller


def advance_pathway_order_controller(
    controller: dict[str, Any],
) -> PathwayStepOutcome:
    """Advance exactly one existing durable phase/provider safe boundary."""
    phase = str(controller.get('run_phase') or 'calibration_generation')
    if phase == 'flat_full_audit_confirmation':
        workload = dict(controller.get('classifier_workload_summary') or {})
        return PathwayStepOutcome(
            'waiting',
            phase,
            pending_confirmation={'workload': workload},
        )
    classifier_contract_version = int(
        controller.get('classifier_contract_version', 1) or 1
    )
    if phase.startswith('flat_full_audit') and classifier_contract_version == 2:
        compatible_batches = _durable_audit_artifacts(
            controller, 'audit_classifier_set_batch'
        )
        preserved_set_cursor = int(
            controller.get('audit_classifier_set_cursor', 0) or 0
        )
        preserved_batch_index = int(
            controller.get('audit_global_classifier_batch_index', 0) or 0
        )
        controller.update({
            'classifier_contract_version': CLASSIFIER_CONTRACT_VERSION,
            'classifier_v2_artifacts_reused': True,
            'classifier_v2_batch_count': len(compatible_batches),
        })
        _commit_durable_controller(
            controller,
            phase=phase,
            event_message=(
                'Migrated final audit to sparse classifier contract v3; '
                f'reused {len(compatible_batches)} version-2 batches and '
                f'preserved set cursor {preserved_set_cursor} with global '
                f'batch index {preserved_batch_index}'
            ),
        )
        return PathwayStepOutcome('continue', phase)
    if phase.startswith('flat_full_audit') and classifier_contract_version < CLASSIFIER_CONTRACT_VERSION:
        legacy_batches = _durable_audit_artifacts(
            controller, 'audit_classifier_batch'
        )
        controller.update({
            'classifier_contract_version': CLASSIFIER_CONTRACT_VERSION,
            'legacy_classifier_artifacts_superseded': True,
            'legacy_classifier_batch_count': len(legacy_batches),
            'audit_agent_index': 0,
            'audit_pair_cursor': 0,
            'audit_qwen_batch_index': 0,
            'audit_classifier_set_cursor': 0,
            'audit_global_classifier_batch_index': 0,
            'classifier_workload_confirmed': False,
            'run_phase': 'flat_full_audit_prepare',
        })
        _commit_durable_controller(
            controller,
            phase='flat_full_audit_prepare',
            event_message=(
                'Migrated interrupted final audit to classifier contract v3; '
                f'{len(legacy_batches)} legacy classifier batches retained as '
                'superseded audit history'
            ),
        )
        return PathwayStepOutcome('continue', 'flat_full_audit_prepare')
    phase = str(controller.get('run_phase') or phase)
    if phase in {
        'flat_full_audit_classifier',
        'flat_full_audit_elimination',
        'flat_full_audit_aggregate',
    } and _queue_targeted_audit_repair(controller):
        return PathwayStepOutcome('continue', str(controller['run_phase']))
    dispatch = {
        'calibration_generation': _advance_durable_builder_batch,
        'population_generation': _advance_durable_builder_batch,
        'calibration_depth_reduction': _advance_durable_depth_reduction,
        'flat_full_audit_prepare': _advance_durable_audit_prepare,
        'flat_full_audit_qwen': _advance_durable_audit_qwen,
        'flat_full_audit_classifier': _advance_durable_audit_classifier,
        'flat_full_audit_elimination': _advance_durable_audit_elimination,
        'flat_full_audit_aggregate': _advance_durable_audit_aggregate,
    }
    try:
        if phase == 'saving':
            _finalize_durable_completed_infusion(controller)
            return PathwayStepOutcome(
                'published',
                'complete',
                result=copy.deepcopy(controller.get('_result_payload') or {}),
            )
        if phase == 'complete':
            return PathwayStepOutcome(
                'published',
                phase,
                result=copy.deepcopy(controller.get('_result_payload') or {}),
            )
        advance = dispatch.get(phase)
        if advance is None:
            raise RuntimeError(f'Unsupported durable run phase: {phase}')
        paused = bool(advance(controller))
        next_phase = str(controller.get('run_phase') or phase)
        if controller.get('_execution_error'):
            return PathwayStepOutcome(
                'child_failed',
                next_phase,
                error=str(controller['_execution_error']),
            )
        if paused and next_phase == 'flat_full_audit_confirmation':
            return PathwayStepOutcome(
                'waiting',
                next_phase,
                pending_confirmation={
                    'workload': copy.deepcopy(
                        controller.get('classifier_workload_summary') or {}
                    )
                },
            )
        return PathwayStepOutcome('continue', next_phase)
    except Exception as exc:
        _release_embedding_scorer(controller)
        error_text = str(exc) or exc.__class__.__name__
        try:
            diagnostic_payload = {
                'schema_version': 'pathway_failure_diagnostic.v1',
                'error_type': exc.__class__.__name__,
                'message': error_text,
                'phase': str(controller.get('run_phase') or phase),
                'depth': int(
                    controller.get(
                        'pending_reduction_depth', controller.get('group_size', 0)
                    ) or 0
                ),
                'profile_index': controller.get('profile_index'),
                'details': copy.deepcopy(getattr(exc, 'diagnostics', {}) or {}),
            }
            repository = _durable_repository(controller)
            prior = repository.restore(str(controller['durable_project_id']))
            failure_sequence = int(prior.checkpoint.sequence) + 1
            restored = repository.fail(
                str(controller['durable_project_id']),
                error_text,
                artifact_writes=[ArtifactWrite(
                    key=f'diagnostic.failure.s{failure_sequence:08d}',
                    relative_path=f'diagnostics/failure_{failure_sequence:08d}.json',
                    artifact_type='failure_diagnostic',
                    data=diagnostic_payload,
                )],
            )
            hydrated = _hydrate_durable_controller(
                restored,
                _durable_repository(controller),
                context=_execution_context(controller),
            )
            controller.clear()
            controller.update(hydrated)
        except Exception:
            pass
        return PathwayStepOutcome(
            'child_failed',
            str(controller.get('run_phase') or phase),
            error=error_text,
        )


def publish_pathway_order_batch(
    context: PathwayExecutionContext,
    *,
    project_id: str,
    batch: dict[str, Any],
) -> dict[str, Any]:
    """Publish the same aggregate artifacts after every order succeeds."""
    if not batch_canonical_ready(batch):
        raise PathwayOrderError(
            'Every Pathway order must complete before canonical publication'
        )
    source_manifest = (batch.get('shared_runtime') or {}).get('source_manifest')
    if not isinstance(source_manifest, dict):
        raise PathwayOrderError(
            'Canonical publication requires a Profile Builder manifest'
        )
    aggregate = aggregate_pathway_order_batch(
        batch=batch,
        source_manifest=source_manifest,
    )
    # Checkpoint JSON sorts object keys; restore the required CSV column order.
    if any(set(row) != set(DETAILED_PATHWAY_COLUMNS) for row in aggregate['rows']):
        raise PathwayOrderError('Detailed Pathway CSV columns changed.')
    rows = [
        {column: row[column] for column in DETAILED_PATHWAY_COLUMNS}
        for row in aggregate['rows']
    ]
    aggregate['rows'] = rows
    normalized_rows = _aggregate_normalized_rows(rows)
    bundle_payload = _build_memory_pathway_bundle_payload(
        rows,
        source_run_id=batch.get('source_run_id'),
        pathway_order={
            'batch_result': aggregate['batch_result'],
            'order_definitions': [
                copy.deepcopy(runtime['order'])
                for runtime in batch.get('orders') or []
            ],
        },
    )
    manifest = _validate_order_publication_payload(
        aggregate, normalized_rows, bundle_payload
    )
    aggregate_controller = {
        'mode': 'pathway_order_batch_aggregate',
        'run_phase': 'saving',
        'pathway_batch_run_id': batch['batch_run_id'],
        'source_run_id': batch.get('source_run_id'),
        'rows': rows,
        'normalized_rows': normalized_rows,
    }
    restored = context.repository.start_run(
        str(project_id),
        frozen_input={
            'mode': 'pathway_order_batch_aggregate',
            'batch_run_id': batch['batch_run_id'],
            'source_run_id': batch.get('source_run_id'),
            'source_manifest_fingerprint': batch.get(
                'source_manifest_fingerprint'
            ),
            'orders': [
                copy.deepcopy(runtime['order'])
                for runtime in batch.get('orders') or []
            ],
        },
        controller=_serialise_durable_controller(aggregate_controller),
        cursor={'run_phase': 'saving'},
        progress={
            'phase': 'Saving',
            'status_text': 'Publishing completed Pathway order batch',
        },
    )
    run_id = restored.checkpoint.run_id
    paths = context.repository.store.run_paths(str(project_id), run_id)
    csv_text = pd.DataFrame(rows).to_csv(index=False)
    normalized_text = pd.DataFrame(normalized_rows).to_csv(index=False)
    batch_result_path = paths.outputs_dir / 'pathway_order_batch_result.json'
    for path, content in (
        (paths.pathways_csv, csv_text),
        (paths.simulation_ready_csv, normalized_text),
    ):
        AtomicTextFile(path).write(content)
    bundle_stored = atomic_write_json_gzip(paths.bundle_json, bundle_payload)
    batch_result_stored = atomic_write_json_gzip(
        batch_result_path,
        aggregate['batch_result'],
    )
    manifest_stored = atomic_write_json_gzip(
        paths.outputs_dir / 'agent_grounding_manifest.json',
        manifest,
    )
    canonical_path = agent_grounding_memory_pathway_path(
        Path(__file__).resolve().parents[3], manifest['run_id']
    )
    plain_paths = {
        'output.pathways_csv': paths.pathways_csv,
        'output.simulation_ready_csv': paths.simulation_ready_csv,
    }
    references = {
        key: context.repository.register_plain_file(
            str(project_id),
            run_id,
            relative_path=paths.relative(path),
            artifact_type=key.rsplit('.', 1)[-1],
        )
        for key, path in plain_paths.items()
    }
    references.update({
        'output.bundle_json': ArtifactReference.from_dict({
            'path': paths.relative(bundle_stored.path),
            'sha256': bundle_stored.sha256,
            'artifact_type': 'bundle_json',
        }),
        'output.pathway_order_batch_result': ArtifactReference.from_dict({
            'path': paths.relative(batch_result_stored.path),
            'sha256': batch_result_stored.sha256,
            'artifact_type': 'pathway_order_batch_result',
        }),
    })
    aggregate_controller['run_phase'] = 'complete'
    context.repository.commit(
        str(project_id),
        phase='complete',
        cursor={'run_phase': 'complete'},
        controller=_serialise_durable_controller(aggregate_controller),
        progress={
            'phase': 'Complete',
            'status_text': (
                f'Pathway order batch complete — {len(rows)} Agents enriched'
            ),
        },
        artifact_writes=build_chat_profile_artifact_writes(rows),
        artifact_references=references,
        status=ProjectStatus.COMPLETED.value,
        event_message=(
            f'Pathway order batch completed with {len(rows)} Agent rows'
        ),
    )
    profile_publication = context.project_store.load_publication(
        str(project_id), 'profile_builder', required=False
    )
    source_manifest_fingerprint = str(
        batch.get('source_manifest_fingerprint') or ''
    )
    source_payload = {
        'subsystem': 'external',
        'manifest_fingerprint': source_manifest_fingerprint,
    }
    if profile_publication is not None:
        try:
            profile_manifest_path = context.project_store.publication_artifact_path(
                str(project_id), 'profile_builder', 'agent_grounding_manifest'
            )
            current_profile_manifest = normalize_agent_grounding_manifest(
                load_json(profile_manifest_path, expected_type=dict)
            )
        except (OSError, TypeError, ValueError, RuntimeError):
            current_profile_manifest = None
        if current_profile_manifest is not None and current_profile_manifest.get(
            'manifest_fingerprint'
        ) == source_manifest_fingerprint:
            source_payload = {
                'subsystem': 'profile_builder',
                'publication_fingerprint': (
                    profile_publication.publication_fingerprint
                ),
                'manifest_fingerprint': source_manifest_fingerprint,
            }
    publication_artifacts = {
        'agent_grounding_manifest': ArtifactInput.file(
            'output/agent_grounding_manifest.json.gz',
            manifest_stored.path,
            artifact_type='agent_grounding_manifest',
        ),
        'pathways_csv': ArtifactInput.text(
            'output/pathways.csv', csv_text, artifact_type='csv'
        ),
        'simulation_ready_csv': ArtifactInput.text(
            'output/simulation_ready.csv',
            normalized_text,
            artifact_type='csv',
        ),
        'bundle': ArtifactInput.file(
            'output/bundle.json.gz',
            bundle_stored.path,
            artifact_type='memory_pathway_bundle',
        ),
    }
    canonical_backup = None
    if canonical_path.is_file():
        canonical_backup = canonical_path.with_name(
            f'.{canonical_path.name}.{run_id}.backup'
        )
        canonical_backup.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(canonical_path, canonical_backup)
    publication = None
    try:
        atomic_write_json(canonical_path, manifest)
        publication = context.project_store.publish(
            str(project_id),
            'pathway_builder',
            publication_artifacts,
            source=source_payload,
            summary={
                'agent_count': len(rows),
                'agent_type_count': len(
                    {
                        str(agent.get('agent_type'))
                        for agent in list(manifest.get('agents') or [])
                    }
                ),
                'pathways_included': True,
            },
        )
        verified_publication = context.project_store.load_publication(
            str(project_id),
            'pathway_builder',
            required=True,
            validate_artifacts=True,
        )
        if verified_publication.publication_fingerprint != publication.publication_fingerprint:
            raise PathwayOrderError('Pathway publication fingerprint verification failed.')
        if normalize_agent_grounding_manifest(
            load_json(canonical_path, expected_type=dict)
        ) != manifest:
            raise PathwayOrderError(
                'Canonical Pathway handoff differs from the verified publication.'
            )
        batch.update({
            'aggregate_run_id': run_id,
            'canonical_grounding_manifest_path': str(canonical_path.resolve()),
            'batch_result_path': str(batch_result_stored.path.resolve()),
            'project_publication_fingerprint': publication.publication_fingerprint,
        })
        context.order_store.save(str(project_id), batch)
    except Exception:
        # Before publication commits, restore the compatibility mirror.  Once
        # it commits, keep the matching mirror in place: reconciliation can
        # repair a later batch-link save without exposing an old canonical
        # manifest beside a newer verified project publication.
        if publication is None:
            if canonical_backup is None:
                canonical_path.unlink(missing_ok=True)
            else:
                os.replace(canonical_backup, canonical_path)
                canonical_backup = None
        raise
    finally:
        if canonical_backup is not None:
            canonical_backup.unlink(missing_ok=True)
    return {
        'aggregate': aggregate,
        'publication': {
            'revision': publication.revision,
            'fingerprint': publication.publication_fingerprint,
        },
        'paths': {
            'pathways_csv': str(paths.pathways_csv.resolve()),
            'simulation_ready_csv': str(paths.simulation_ready_csv.resolve()),
            'bundle_json': str(bundle_stored.path.resolve()),
            'batch_result': str(batch_result_stored.path.resolve()),
            'canonical_grounding_manifest': str(canonical_path.resolve()),
        },
    }


__all__ = [
    'PathwayExecutionContext',
    'PathwayStepOutcome',
    'advance_pathway_order_controller',
    'apply_pathway_order_resume_llm_overrides',
    'confirm_pathway_order_classifier_workload',
    'interrupt_pathway_order_controller',
    'pathway_order_execution_contract',
    'publish_pathway_order_batch',
    'restore_pathway_order_controller',
    'start_pathway_order_controller',
]
