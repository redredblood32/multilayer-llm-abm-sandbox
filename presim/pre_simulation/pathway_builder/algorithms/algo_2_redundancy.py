"""Algorithm 2: redundancy detection, elimination, and depth gating.

The module is intentionally independent from Streamlit.  UI/controller code
passes normalized pathway items into this layer after each completed depth, and
this layer returns retained records, removed records, pair-score audit rows, and
depth-level metrics.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations, islice, groupby
from typing import Protocol
import hashlib
import json
import math
import re

from .depth_stopping import (
    LEGACY_DEPTH_STOP_RULE, NOVELTY_DEPTH_STOP_RULE, DEFAULT_NOVELTY_THRESHOLD,
    CalibrationReviewError, validate_stopping_settings, novelty_yield,
    decide_novelty_permission,
)

from pre_simulation.pathway_builder.algorithms.pair_stream import PairStream
from pre_simulation.pathway_builder.algorithms.text_duplicate_prefilter import (
    AgentTextCache, prepare_text, duplicate_similarity, TEXT_DUPLICATE_SOURCE, PAIR_BATCH_LIMIT,
)

from pre_simulation.pathway_builder.retrieval.openrouter_embeddings import (
    LOCAL_EMBEDDING_PROVIDER,
    OPENROUTER_EMBEDDING_PROVIDER,
    OPENROUTER_OPENAI_EMBEDDING_MODEL,
    hosted_effective_dimensions,
    normalise_openrouter_model,
    normalise_parallel_requests,
    OpenRouterEmbeddingEncoder,
    normalise_embedding_provider,
)


DEFAULT_STS_MODEL = "cross-encoder/stsb-roberta-large"
DEFAULT_BI_ENCODER_MODEL = "Qwen/Qwen3-Embedding-4B"
DEFAULT_LOCAL_BI_ENCODER_BATCH_SIZE = 200
DEFAULT_OPENROUTER_BI_ENCODER_BATCH_SIZE = 400
CLASSIFIER_CONTRACT_VERSION = 3
COMPATIBLE_CLASSIFIER_CONTRACT_VERSIONS = frozenset({2, 3})
CLASSIFIER_SET_MAX_ITEMS = 20
AUDIT_INPUT_CONTRACT_VERSION = 1


class AuditInputMismatchError(ValueError):
    """Raised when committed audit scores do not describe the durable input."""

    def __init__(self, profile_index: int, diagnostics: dict):
        self.profile_index = int(profile_index)
        self.diagnostics = dict(diagnostics or {})
        missing = int(self.diagnostics.get("missing_scored_record_count", 0) or 0)
        changed = int(self.diagnostics.get("changed_record_count", 0) or 0)
        unscored = int(
            self.diagnostics.get("unscored_durable_record_count", 0) or 0
        )
        pair_mismatches = int(
            self.diagnostics.get("pair_position_mismatch_count", 0) or 0
        )
        super().__init__(
            "Final-audit input mismatch for profile "
            f"{self.profile_index}: {missing} scored record IDs are absent, "
            f"{changed} record IDs changed content, {unscored} durable record "
            f"IDs are unscored, and {pair_mismatches} pair positions differ. "
            "The profile's embedding and classifier artifacts must be recomputed "
            "from the committed builder input."
        )


@dataclass(frozen=True)
class RedundancySettings:
    """Runtime settings for Algorithm 2."""

    max_reasonings_per_group: int = 1
    analyze_within_group: bool = False
    theta_mu: float = 0.70
    theta_mu_upper: float = 0.90
    theta_x: float = 0.55
    theta_k: float = 0.35
    theta_delta: float = 0.05
    depth_patience: int = 1
    depth_stop_rule: str = LEGACY_DEPTH_STOP_RULE
    novelty_yield_threshold: float = DEFAULT_NOVELTY_THRESHOLD
    batch_size: int = 64
    lambda_degree: float = 0.0
    sts_model_name: str = DEFAULT_STS_MODEL
    device: str = "auto"
    encoder_backend: str = "bi_encoder"
    use_sts: bool = False
    bi_encoder_model_name: str = DEFAULT_BI_ENCODER_MODEL
    bi_encoder_threshold: float = 0.30
    bi_encoder_batch_size: int | None = None
    bi_encoder_normalize_embeddings: bool = True
    bi_encoder_truncate_dim: int = 0
    bi_encoder_prompt_name: str = ""
    bi_encoder_prompt: str = ""
    bi_encoder_attention: str = "default"
    use_llm_adjudicator: bool = True
    # Missing legacy settings retain LLM review; fresh runs explicitly opt in.
    population_qwen_only: bool = False
    llm_prompt_batch_size: int = 40
    llm_adjudicator_fail_policy: str = "include"
    comparison_mode: str = "full_audit"
    bi_encoder_provider: str = LOCAL_EMBEDDING_PROVIDER
    bi_encoder_parallel_requests: int | None = None

    @property
    def bi_encoder_effective_dimensions(self) -> int | None:
        return hosted_effective_dimensions(
            self.bi_encoder_provider, self.bi_encoder_model_name, self.bi_encoder_truncate_dim
        )

    def __post_init__(self) -> None:
        if type(self.population_qwen_only) is not bool:
            raise ValueError("population_qwen_only must be a boolean")
        # Retired STS settings remain in the wire format, but never affect execution.
        # Ignore their values rather than parsing obsolete model/batch controls.
        object.__setattr__(self, "use_sts", False)
        object.__setattr__(self, "sts_model_name", DEFAULT_STS_MODEL)
        object.__setattr__(self, "batch_size", 64)
        object.__setattr__(self, "bi_encoder_threshold", 0.30)
        if self.encoder_backend != "lexical_fallback":
            object.__setattr__(self, "encoder_backend", "bi_encoder")
        validate_stopping_settings(self.depth_stop_rule, self.novelty_yield_threshold, self.depth_patience)
        provider = normalise_embedding_provider(self.bi_encoder_provider)
        if self.bi_encoder_batch_size is None:
            provider_default = (
                DEFAULT_OPENROUTER_BI_ENCODER_BATCH_SIZE
                if provider == OPENROUTER_EMBEDDING_PROVIDER
                else DEFAULT_LOCAL_BI_ENCODER_BATCH_SIZE
            )
            object.__setattr__(self, "bi_encoder_batch_size", provider_default)
        if provider == OPENROUTER_EMBEDDING_PROVIDER:
            model = normalise_openrouter_model(self.bi_encoder_model_name)
            object.__setattr__(self, "bi_encoder_model_name", model)
            parallel = normalise_parallel_requests(self.bi_encoder_parallel_requests, model)
            if model == OPENROUTER_OPENAI_EMBEDDING_MODEL:
                if not 1 <= self.bi_encoder_batch_size <= 512:
                    raise ValueError("OpenAI embedding batch size must be from 1 to 512.")
                if self.bi_encoder_truncate_dim not in (0, 3072):
                    raise ValueError("OpenAI embeddings require their native 3072 dimensions.")
                # OpenAI uses plain mechanism text and the full native width.
                object.__setattr__(self, "device", "auto")
                object.__setattr__(self, "bi_encoder_truncate_dim", 0)
                object.__setattr__(self, "bi_encoder_prompt_name", "")
                object.__setattr__(self, "bi_encoder_prompt", "")
                object.__setattr__(self, "bi_encoder_attention", "default")
        else:
            parallel = 1
        object.__setattr__(self, "bi_encoder_parallel_requests", parallel)
        lower = float(self.theta_mu)
        upper = float(self.theta_mu_upper)
        if not (0.0 <= lower <= upper <= 1.0):
            raise ValueError(
                "Algorithm 2 thresholds must satisfy "
                "0 <= theta_mu <= theta_mu_upper <= 1."
            )


@dataclass(frozen=True)
class PathwayRecord:
    """One independently scored reasoning path."""

    record_id: str
    agent_id: str
    depth: int
    group: tuple[str, ...]
    reasoning: str
    explanation: str = ""
    quality_score: float = 1.0
    generation_order: int = 0
    source_item_index: int = 0
    source_reasoning_index: int = 0
    source_kind: str = ""
    removal_stage: str = "kept"
    matched_record_id: str = ""
    best_cross_depth_score: float = 0.0
    similarity_score: float = 0.0
    similarity_source: str = ""
    sts_similarity: float = 0.0

    def with_decision(
        self,
        *,
        removal_stage: str,
        matched_record_id: str = "",
        best_cross_depth_score: float | None = None,
        similarity_score: float | None = None,
        similarity_source: str | None = None,
        sts_similarity: float | None = None,
    ) -> "PathwayRecord":
        return PathwayRecord(
            record_id=self.record_id,
            agent_id=self.agent_id,
            depth=self.depth,
            group=self.group,
            reasoning=self.reasoning,
            explanation=self.explanation,
            quality_score=self.quality_score,
            generation_order=self.generation_order,
            source_item_index=self.source_item_index,
            source_reasoning_index=self.source_reasoning_index,
            source_kind=self.source_kind,
            removal_stage=removal_stage,
            matched_record_id=matched_record_id,
            best_cross_depth_score=(
                self.best_cross_depth_score
                if best_cross_depth_score is None
                else float(best_cross_depth_score)
            ),
            similarity_score=(
                self.similarity_score
                if similarity_score is None
                else float(similarity_score)
            ),
            similarity_source=(
                self.similarity_source
                if similarity_source is None
                else str(similarity_source or "")
            ),
            sts_similarity=(
                self.sts_similarity if sts_similarity is None else float(sts_similarity)
            ),
        )


@dataclass(frozen=True)
class SemanticPairScore:
    """Audit score for one structurally eligible pair."""

    stage: str
    left_id: str
    right_id: str
    left_depth: int
    right_depth: int
    left_group: tuple[str, ...]
    right_group: tuple[str, ...]
    similarity_score: float
    similarity_source: str = ""
    sts_similarity: float = 0.0
    bi_encoder_similarity: float = 0.0
    bi_encoder_gate_decision: str = "not_run"
    sts_evaluated: bool = False
    left_mechanism: str = ""
    right_mechanism: str = ""
    left_explanation: str = ""
    right_explanation: str = ""
    is_redundant: bool = False
    llm_decision: str = ""
    llm_adjudicated: bool = False
    llm_error: str = ""
    comparison_status: str = "evaluated"
    skip_reason: str = ""
    structural_relation: str = ""
    shared_variables: tuple[str, ...] = ()
    classifier_request_id: str = ""
    classifier_batch_index: int = 0
    classifier_batch_position: int = 0
    classifier_batch_size: int = 0
    classifier_attempt_count: int = 0


@dataclass(frozen=True)
class DepthRedundancyResult:
    """Algorithm 2 result for one agent at one completed depth."""

    agent_id: str
    depth: int
    raw_records: list[PathwayRecord]
    retained_records: list[PathwayRecord]
    removed_records: list[PathwayRecord]
    pair_scores: list[SemanticPairScore]
    retained_items: list[dict]
    metrics: dict


@dataclass(frozen=True)
class FlatRedundancyResult:
    """Full-audit result for one agent's complete multi-depth pathspace."""

    agent_id: str
    raw_records: list[PathwayRecord]
    retained_records: list[PathwayRecord]
    removed_records: list[PathwayRecord]
    pair_scores: list[SemanticPairScore]
    retained_items: list[dict]
    metrics: dict


@dataclass(frozen=True)
class ClassifierCandidateEnvelope:
    """One agent-local candidate carried through a run-level classifier batch."""

    profile_index: int
    agent_id: str
    audit_scope: str
    depth: int | None
    stage: str
    local_position: int
    score: SemanticPairScore


@dataclass
class _DepthFullAuditState:
    profile_index: int
    agent_id: str
    current_items: list[dict]
    lower_records: list[PathwayRecord]
    depth: int
    raw_records: list[PathwayRecord]
    retained_by_id: dict[str, PathwayRecord]
    removed_by_id: dict[str, PathwayRecord]
    all_pair_scores: list[SemanticPairScore]
    cross_scores: list[SemanticPairScore]
    progress_callback: object = None


@dataclass
class _FlatFullAuditState:
    profile_index: int
    agent_id: str
    raw_items: list[dict]
    raw_records: list[PathwayRecord]
    qwen_scores: list[SemanticPairScore]
    progress_callback: object = None


class SemanticScorer(Protocol):
    """Interface implemented by embedding and test scorers."""

    def score_pairs(
        self,
        pairs: list[tuple[PathwayRecord, PathwayRecord]],
        *,
        stage: str,
        settings: RedundancySettings,
    ) -> list[SemanticPairScore]:
        """Return one semantic score per pair in the same order."""

    def warm_embeddings(
        self,
        texts: list[str],
        *,
        settings: RedundancySettings,
    ) -> None:
        """Populate any reusable embedding cache for the supplied texts."""


class PairAdjudicator(Protocol):
    """Interface implemented by LLM redundancy adjudicators."""

    def adjudicate(
        self,
        scores: list[SemanticPairScore],
    ) -> list[SemanticPairScore]:
        """Return updated scores in the same order."""


def _notify_progress(progress_callback, step_label: str, **metadata) -> None:
    """Best-effort Algorithm 2 progress notification for UI callers."""
    if not callable(progress_callback):
        return
    try:
        progress_callback(step_label=step_label, **metadata)
    except Exception:
        pass


def _normalise_group(group) -> tuple[str, ...]:
    return tuple(sorted(str(var).strip() for var in group or [] if str(var).strip()))


def _normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def _pathway_mechanism_text(item, fallback="") -> str:
    if not isinstance(item, dict):
        return str(fallback or "").strip()
    return str(
        item.get(
            "mechanism",
            item.get("reasoning", fallback),
        )
        or fallback
        or ""
    ).strip()


def _pathway_explanation_text(item) -> str:
    if not isinstance(item, dict):
        return ""
    return str(item.get("explanation", "") or "").strip()


def _pathway_entries(item) -> list[dict]:
    if not isinstance(item, dict):
        return []
    entries = item.get("entries", [])
    clean_entries = []
    if isinstance(entries, list) and entries:
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            mechanism = _pathway_mechanism_text(entry)
            if mechanism:
                clean_entries.append({
                    "mechanism": mechanism,
                    "explanation": _pathway_explanation_text(entry),
                    "reasoning": mechanism,
                })
    if clean_entries:
        return clean_entries

    reasonings = item.get("reasonings", [])
    if isinstance(reasonings, str):
        reasonings = [reasonings]
    if not isinstance(reasonings, list):
        return []
    for reasoning in reasonings:
        mechanism = str(reasoning or "").strip()
        if mechanism:
            clean_entries.append({
                "mechanism": mechanism,
                "explanation": "",
                "reasoning": mechanism,
            })
    return clean_entries


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-zA-Z0-9_]+", _normalise_text(text)))


def _clamp_score(value) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(score):
        return 0.0
    return max(0.0, min(1.0, score))


def _make_pair_score(
    left: PathwayRecord,
    right: PathwayRecord,
    *,
    stage: str,
    settings: RedundancySettings,
    similarity_score: float,
    similarity_source: str,
    sts_similarity: float = 0.0,
    bi_encoder_similarity: float = 0.0,
    bi_encoder_gate_decision: str = "not_run",
    sts_evaluated: bool = False,
    is_redundant: bool | None = None,
) -> SemanticPairScore:
    similarity_score = _clamp_score(similarity_score)
    sts_similarity = _clamp_score(sts_similarity)
    bi_encoder_similarity = _clamp_score(bi_encoder_similarity)
    if is_redundant is None:
        is_redundant = similarity_score >= settings.theta_mu
    return SemanticPairScore(
        stage=stage,
        left_id=left.record_id,
        right_id=right.record_id,
        left_depth=left.depth,
        right_depth=right.depth,
        left_group=left.group,
        right_group=right.group,
        similarity_score=similarity_score,
        similarity_source=str(similarity_source or ""),
        sts_similarity=sts_similarity,
        bi_encoder_similarity=bi_encoder_similarity,
        bi_encoder_gate_decision=str(bi_encoder_gate_decision or "not_run"),
        sts_evaluated=bool(sts_evaluated),
        left_mechanism=left.reasoning,
        right_mechanism=right.reasoning,
        left_explanation=left.explanation,
        right_explanation=right.explanation,
        is_redundant=bool(is_redundant),
    )


class LexicalFallbackScorer:
    """Cheap deterministic fallback used when semantic encoders are unavailable."""

    def warm_embeddings(
        self,
        texts: list[str],
        *,
        settings: RedundancySettings,
    ) -> None:
        """Lexical scoring has no model cache to warm."""
        return None

    def score_pairs(
        self,
        pairs: list[tuple[PathwayRecord, PathwayRecord]],
        *,
        stage: str,
        settings: RedundancySettings,
    ) -> list[SemanticPairScore]:
        scores = []
        for left, right in pairs:
            left_tokens = _token_set(left.reasoning)
            right_tokens = _token_set(right.reasoning)
            if not left_tokens and not right_tokens:
                similarity = 1.0
            elif not left_tokens or not right_tokens:
                similarity = 0.0
            else:
                similarity = len(left_tokens & right_tokens) / len(
                    left_tokens | right_tokens
                )
            scores.append(
                _make_pair_score(
                    left,
                    right,
                    stage=stage,
                    settings=settings,
                    similarity_score=similarity,
                    similarity_source="lexical_fallback",
                )
            )
        return scores


class SemanticModelScorer:
    """Embedding similarity scorer; retired STS settings are ignored."""

    def __init__(
        self,
        settings: RedundancySettings,
        *,
        openrouter_config_provider=None,
    ):
        self.settings = settings
        self._openrouter_config_provider = openrouter_config_provider
        self._bi_encoder_model = None
        self._bi_embedding_cache = OrderedDict()
        self._cache_counts = defaultdict(int)

    def close(self):
        if isinstance(self._bi_encoder_model, OpenRouterEmbeddingEncoder):
            self._bi_encoder_model.close()
        self._bi_embedding_cache.clear()

    def cache_metrics(self) -> dict:
        return {
            "bi_encoder_embedding_cache_hit_count": int(
                self._cache_counts.get("bi_encoder_embedding_cache_hit_count", 0)
            ),
            "bi_encoder_embedding_cache_miss_count": int(
                self._cache_counts.get("bi_encoder_embedding_cache_miss_count", 0)
            ),
            "sts_pair_cache_hit_count": 0,
            "sts_pair_cache_miss_count": 0,
            "sts_pair_dedup_count": 0,
        }

    def _device_arg(self):
        device = str(self.settings.device or "auto").strip()
        if not device or device == "auto":
            return {}
        return {"device": device}

    def _load_bi_encoder_model(self):
        if self._bi_encoder_model is None:
            if self._bi_encoder_provider(self.settings) == OPENROUTER_EMBEDDING_PROVIDER:
                self._bi_encoder_model = OpenRouterEmbeddingEncoder(
                    (
                        self._openrouter_config_provider
                        if self._openrouter_config_provider is not None
                        else {}
                    ),
                    model=self.settings.bi_encoder_model_name,
                    parallel_requests=self.settings.bi_encoder_parallel_requests,
                )
                return self._bi_encoder_model

            from sentence_transformers import SentenceTransformer

            model_kwargs = {}
            attention = str(
                self.settings.bi_encoder_attention or "default"
            ).strip()
            if attention and attention != "default":
                model_kwargs["attn_implementation"] = attention

            kwargs = self._device_arg()
            if model_kwargs:
                kwargs["model_kwargs"] = model_kwargs

            self._bi_encoder_model = SentenceTransformer(
                self.settings.bi_encoder_model_name,
                **kwargs,
            )
            tokenizer = getattr(self._bi_encoder_model, "tokenizer", None)
            if tokenizer is not None:
                try:
                    tokenizer.padding_side = "left"
                except Exception:
                    pass
        return self._bi_encoder_model

    @staticmethod
    def _bi_encoder_provider(settings: RedundancySettings) -> str:
        return normalise_embedding_provider(
            getattr(settings, "bi_encoder_provider", LOCAL_EMBEDDING_PROVIDER)
        )

    @classmethod
    def _effective_bi_encoder_model(cls, settings: RedundancySettings) -> str:
        if cls._bi_encoder_provider(settings) == OPENROUTER_EMBEDDING_PROVIDER:
            return normalise_openrouter_model(settings.bi_encoder_model_name)
        return str(settings.bi_encoder_model_name or DEFAULT_BI_ENCODER_MODEL)

    def _encode_bi_encoder_texts(
        self,
        texts: list[str],
        settings: RedundancySettings,
    ):
        encode_kwargs = {
            "batch_size": max(1, int(settings.bi_encoder_batch_size or 1)),
            "show_progress_bar": False,
            "convert_to_numpy": True,
            "normalize_embeddings": bool(settings.bi_encoder_normalize_embeddings),
        }
        prompt = str(settings.bi_encoder_prompt or "").strip()
        prompt_name = str(settings.bi_encoder_prompt_name or "").strip()
        if prompt:
            encode_kwargs["prompt"] = prompt
        elif prompt_name:
            encode_kwargs["prompt_name"] = prompt_name

        try:
            truncate_dim = int(settings.bi_encoder_truncate_dim or 0)
        except (TypeError, ValueError):
            truncate_dim = 0
        if truncate_dim > 0:
            maximum_dimension = (
                4096
                if self._bi_encoder_provider(settings)
                == OPENROUTER_EMBEDDING_PROVIDER
                else 2560
            )
            encode_kwargs["truncate_dim"] = max(
                32,
                min(maximum_dimension, truncate_dim),
            )

        return self._load_bi_encoder_model().encode(texts, **encode_kwargs)

    @staticmethod
    def _bi_embedding_cache_key(text: str, settings: RedundancySettings) -> tuple:
        provider = SemanticModelScorer._bi_encoder_provider(settings)
        return (
            provider,
            SemanticModelScorer._effective_bi_encoder_model(settings),
            str(settings.device or "auto"),
            bool(settings.bi_encoder_normalize_embeddings),
            int(settings.bi_encoder_truncate_dim or 0),
            str(settings.bi_encoder_prompt_name or ""),
            str(settings.bi_encoder_prompt or ""),
            str(settings.bi_encoder_attention or "default"),
            text if settings.bi_encoder_model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL else _normalise_text(text),
        )

    def warm_embeddings(
        self,
        texts: list[str],
        *,
        settings: RedundancySettings,
    ) -> None:
        """Embed unique cache misses from one or more profile-scoped workloads."""
        bounded_cache = self.settings.bi_encoder_model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL
        seen_keys: set[tuple] = set()
        missing_texts: list[str] = []
        missing_keys: list[tuple] = []
        for text in texts or []:
            clean_text = str(text or "")
            key = self._bi_embedding_cache_key(clean_text, settings)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            if key in self._bi_embedding_cache:
                if bounded_cache:
                    self._bi_embedding_cache.move_to_end(key)
                self._cache_counts["bi_encoder_embedding_cache_hit_count"] += 1
                continue
            self._cache_counts["bi_encoder_embedding_cache_miss_count"] += 1
            missing_texts.append(clean_text)
            missing_keys.append(key)

        if not missing_texts:
            return
        embeddings = self._encode_bi_encoder_texts(missing_texts, settings)
        if len(embeddings) != len(missing_texts):
            raise RuntimeError("bi_encoder_embedding_count_mismatch")
        if settings.depth_stop_rule == NOVELTY_DEPTH_STOP_RULE:
            import numpy as np
            for embedding in embeddings:
                vector = np.asarray(embedding, dtype=float)
                if not vector.size or not np.isfinite(vector).all() or np.linalg.norm(vector) <= 0:
                    raise CalibrationReviewError("Invalid embedding values. Retry the depth review.")
        for key, embedding in zip(missing_keys, embeddings):
            # Copy the row so evicting one window releases its backing matrix.
            self._bi_embedding_cache[key] = embedding.copy() if bounded_cache else embedding
        if bounded_cache:
            # 8192 native float32 vectors occupy 96 MiB. The current window
            # holds at most 512 texts x 16 requests and survives eviction.
            while len(self._bi_embedding_cache) > 8192:
                self._bi_embedding_cache.popitem(last=False)

    @staticmethod
    def _embedding_similarity(left_embedding, right_embedding) -> float:
        import numpy as np

        left = np.asarray(left_embedding, dtype=float).reshape(-1)
        right = np.asarray(right_embedding, dtype=float).reshape(-1)
        if left.size == 0 or right.size == 0 or left.size != right.size:
            return 0.0
        denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
        if denominator <= 0.0:
            return 0.0
        return _clamp_score(float(np.dot(left, right) / denominator))

    def _score_bi_encoder_pairs(
        self,
        pairs: list[tuple[PathwayRecord, PathwayRecord]],
        settings: RedundancySettings,
    ) -> list[float]:
        self.warm_embeddings(
            [text for pair in pairs for text in (pair[0].reasoning, pair[1].reasoning)],
            settings=settings,
        )

        return [
            self._embedding_similarity(
                self._bi_embedding_cache.get(
                    self._bi_embedding_cache_key(str(left.reasoning or ""), settings)
                ),
                self._bi_embedding_cache.get(
                    self._bi_embedding_cache_key(str(right.reasoning or ""), settings)
                ),
            )
            for left, right in pairs
        ]

    def score_pairs(
        self,
        pairs: list[tuple[PathwayRecord, PathwayRecord]],
        *,
        stage: str,
        settings: RedundancySettings,
    ) -> list[SemanticPairScore]:
        if not pairs:
            return []
        try:
            bi_scores = self._score_bi_encoder_pairs(pairs, settings)
        except Exception:
            if self.settings.bi_encoder_model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL:
                raise
            # Preserve the existing fallback contract. Calibration/full audit
            # reject lexical results and keep the failed review retryable.
            return LexicalFallbackScorer().score_pairs(
                pairs, stage=stage, settings=settings,
            )
        return [
            _make_pair_score(
                left,
                right,
                stage=stage,
                settings=settings,
                similarity_score=_clamp_score(bi_scores[position]),
                similarity_source="bi_encoder",
                bi_encoder_similarity=_clamp_score(bi_scores[position]),
                bi_encoder_gate_decision="primary_score",
                sts_evaluated=False,
            )
            for position, (left, right) in enumerate(pairs)
        ]


def make_semantic_scorer(
    settings: RedundancySettings,
    *,
    openrouter_config_provider=None,
) -> SemanticScorer:
    """Return the configured scorer, falling back gracefully when unavailable."""
    if str(settings.encoder_backend or "").strip() == "lexical_fallback":
        return LexicalFallbackScorer()
    if (
        normalise_embedding_provider(
            getattr(settings, "bi_encoder_provider", LOCAL_EMBEDDING_PROVIDER)
        )
        != OPENROUTER_EMBEDDING_PROVIDER
    ):
        try:
            import sentence_transformers  # noqa: F401
        except Exception:
            return LexicalFallbackScorer()
    return SemanticModelScorer(
        settings,
        openrouter_config_provider=openrouter_config_provider,
    )


# Import compatibility only: this alias never loads a cross encoder.
CrossEncoderSemanticScorer = SemanticModelScorer


def flatten_pathway_items(
    items: list[dict],
    *,
    agent_id,
    depth: int | None = None,
    max_reasonings_per_group: int = 1,
) -> list[PathwayRecord]:
    """Flatten normalized pathway items into one record per mechanism string."""
    records = []
    per_group_counts: dict[tuple[str, ...], int] = defaultdict(int)
    max_per_group = max(1, int(max_reasonings_per_group or 1))
    order = 0
    clean_agent_id = str(agent_id)

    for item_index, item in enumerate(items or []):
        if not isinstance(item, dict):
            continue
        item_depth = int(item.get("group_size", 0) or 0)
        if depth is not None and item_depth != int(depth):
            continue
        if item_depth <= 0:
            continue

        if item.get("kind") == "edge":
            group = _normalise_group([item.get("source_var"), item.get("target_var")])
            if len(group) != 2 or per_group_counts[group] >= max_per_group:
                continue
            mechanism = _pathway_mechanism_text(item)
            if not mechanism:
                continue
            reason_index = per_group_counts[group]
            record_id = f"{clean_agent_id}:d{item_depth}:i{item_index}:r{reason_index}"
            records.append(
                PathwayRecord(
                    record_id=record_id,
                    agent_id=clean_agent_id,
                    depth=item_depth,
                    group=group,
                    reasoning=mechanism,
                    explanation=_pathway_explanation_text(item),
                    generation_order=order,
                    source_item_index=item_index,
                    source_reasoning_index=reason_index,
                    source_kind="edge",
                )
            )
            per_group_counts[group] += 1
            order += 1
            continue

        if item.get("kind") != "pathway":
            continue

        group = _normalise_group(item.get("variables", []))
        if len(group) != item_depth:
            continue
        entries = _pathway_entries(item)
        if not entries:
            continue

        seen_text = set()
        for source_reasoning_index, entry in enumerate(entries):
            if per_group_counts[group] >= max_per_group:
                break
            mechanism = _pathway_mechanism_text(entry)
            normalised_reasoning = _normalise_text(mechanism)
            if not mechanism or not normalised_reasoning:
                continue
            if normalised_reasoning in seen_text:
                continue
            seen_text.add(normalised_reasoning)
            reason_index = per_group_counts[group]
            record_id = f"{clean_agent_id}:d{item_depth}:i{item_index}:r{source_reasoning_index}"
            records.append(
                PathwayRecord(
                    record_id=record_id,
                    agent_id=clean_agent_id,
                    depth=item_depth,
                    group=group,
                    reasoning=mechanism,
                    explanation=_pathway_explanation_text(entry),
                    generation_order=order,
                    source_item_index=item_index,
                    source_reasoning_index=source_reasoning_index,
                    source_kind="pathway",
                )
            )
            per_group_counts[group] += 1
            order += 1

    return records


def rebuild_items_from_records(
    source_items: list[dict],
    retained_records: list[PathwayRecord],
) -> list[dict]:
    """Rebuild normalized pathway items with only retained reasoning records."""
    retained_by_item: dict[int, list[PathwayRecord]] = defaultdict(list)
    for record in retained_records or []:
        retained_by_item[int(record.source_item_index)].append(record)

    rebuilt = []
    for item_index, item in enumerate(source_items or []):
        records = sorted(
            retained_by_item.get(item_index, []),
            key=lambda record: (record.source_reasoning_index, record.generation_order),
        )
        if not records:
            continue
        clean_item = dict(item)
        if item.get("kind") == "edge":
            for record in records:
                rebuilt_edge = dict(clean_item)
                rebuilt_edge["mechanism"] = record.reasoning
                rebuilt_edge["explanation"] = record.explanation
                rebuilt_edge["reasoning"] = record.reasoning
                rebuilt.append(rebuilt_edge)
            continue
        if item.get("kind") == "pathway":
            clean_item["entries"] = [
                {
                    "mechanism": record.reasoning,
                    "explanation": record.explanation,
                    "reasoning": record.reasoning,
                }
                for record in records
            ]
            clean_item["reasonings"] = [record.reasoning for record in records]
            if clean_item["reasonings"]:
                rebuilt.append(clean_item)
    return rebuilt


def _candidate_same_group_pairs(records: list[PathwayRecord]):
    by_group = defaultdict(list)
    for record in records:
        by_group[record.group].append(record)
    return PairStream(lambda: (pair for group in by_group.values()
                              for pair in combinations(group, 2)))


def _candidate_same_group_pairs_pruning_order(records: list[PathwayRecord]):
    pairs = []
    by_group: dict[tuple[str, ...], list[PathwayRecord]] = defaultdict(list)
    for record in records:
        by_group[record.group].append(record)
    for group_records in by_group.values():
        ordered_records = sorted(
            group_records,
            key=lambda record: (record.generation_order, record.record_id),
        )
        for gap in range(1, len(ordered_records)):
            for left_index in range(0, len(ordered_records) - gap):
                pairs.append(
                    (
                        ordered_records[left_index],
                        ordered_records[left_index + gap],
                    )
                )
    return pairs


def _candidate_cross_depth_pairs(current_records, lower_records):
    return PairStream(lambda: (
        (current, lower) for current in current_records for lower in lower_records
        if lower.depth < current.depth and set(current.group).intersection(lower.group)
    ))


def _ordered_cross_depth_candidates(
    current: PathwayRecord,
    lower_records: list[PathwayRecord],
) -> list[PathwayRecord]:
    current_group = set(current.group)
    current_text = _normalise_text(current.reasoning)
    candidates = [
        lower
        for lower in lower_records or []
        if lower.depth < current.depth and current_group.intersection(lower.group)
    ]
    return sorted(
        candidates,
        key=lambda lower: (
            0 if _normalise_text(lower.reasoning) == current_text else 1,
            -len(current_group.intersection(lower.group)),
            int(lower.depth),
            int(lower.generation_order),
            str(lower.record_id),
        ),
    )


def _candidate_same_depth_overlap_pairs(records: list[PathwayRecord]):
    return PairStream(lambda: (
        (left, right) for left, right in combinations(records, 2)
        if left.depth == right.depth and left.group != right.group
        and set(left.group).intersection(right.group)
    ))


def _candidate_same_depth_overlap_pairs_indexed(records: list[PathwayRecord]):
    by_variable: dict[str, list[PathwayRecord]] = defaultdict(list)
    for record in records or []:
        for variable in record.group:
            by_variable[str(variable)].append(record)

    seen: set[tuple[str, str]] = set()
    pairs = []
    for variable_records in by_variable.values():
        for left_index, left in enumerate(variable_records):
            for right in variable_records[left_index + 1:]:
                if left.depth != right.depth or left.group == right.group:
                    continue
                pair_key = _pair_identity(left, right)
                if pair_key in seen:
                    continue
                seen.add(pair_key)
                pairs.append((left, right))
    return sorted(
        pairs,
        key=lambda pair: (
            pair[0].depth,
            min(pair[0].generation_order, pair[1].generation_order),
            max(pair[0].generation_order, pair[1].generation_order),
            pair[0].record_id,
            pair[1].record_id,
        ),
    )


def _normalise_comparison_mode(settings: RedundancySettings) -> str:
    mode = str(getattr(settings, "comparison_mode", "") or "").strip().lower()
    return "aggressive_pruning" if mode == "aggressive_pruning" else "full_audit"


def _pair_identity(left: PathwayRecord, right: PathwayRecord) -> tuple[str, str]:
    return tuple(sorted((str(left.record_id), str(right.record_id))))


def _inferred_pair_score(
    left: PathwayRecord,
    right: PathwayRecord,
    *,
    stage: str,
    comparison_status: str,
    skip_reason: str,
    is_redundant: bool = False,
) -> SemanticPairScore:
    return SemanticPairScore(
        stage=stage,
        left_id=left.record_id,
        right_id=right.record_id,
        left_depth=left.depth,
        right_depth=right.depth,
        left_group=left.group,
        right_group=right.group,
        similarity_score=1.0 if is_redundant else 0.0,
        similarity_source="inferred",
        sts_similarity=0.0,
        bi_encoder_similarity=0.0,
        bi_encoder_gate_decision="not_run",
        sts_evaluated=False,
        left_mechanism=left.reasoning,
        right_mechanism=right.reasoning,
        left_explanation=left.explanation,
        right_explanation=right.explanation,
        is_redundant=bool(is_redundant),
        llm_decision="",
        llm_adjudicated=False,
        llm_error="",
        comparison_status=str(comparison_status or "inferred"),
        skip_reason=str(skip_reason or ""),
    )


def _score_sort_key(score: SemanticPairScore):
    return (
        float(score.similarity_score or 0.0),
        1 if str(score.similarity_source or "") == "sts_cross_encoder" else 0,
        float(score.bi_encoder_similarity or 0.0),
    )


class _ComparisonPlanner:
    """Track reusable class-level redundancy and distinctness decisions."""

    def __init__(self, records: list[PathwayRecord]):
        self.parent = {
            str(record.record_id): str(record.record_id)
            for record in records or []
        }
        self.distinct_pairs: set[tuple[str, str]] = set()

    def _ensure(self, record_id: str) -> None:
        clean_id = str(record_id)
        if clean_id not in self.parent:
            self.parent[clean_id] = clean_id

    def find(self, record_id: str) -> str:
        self._ensure(record_id)
        clean_id = str(record_id)
        while self.parent[clean_id] != clean_id:
            self.parent[clean_id] = self.parent[self.parent[clean_id]]
            clean_id = self.parent[clean_id]
        return clean_id

    def _class_pair(self, left_id: str, right_id: str) -> tuple[str, str]:
        left_root = self.find(left_id)
        right_root = self.find(right_id)
        if left_root <= right_root:
            return left_root, right_root
        return right_root, left_root

    def are_same_class(self, left_id: str, right_id: str) -> bool:
        return self.find(left_id) == self.find(right_id)

    def are_distinct(self, left_id: str, right_id: str) -> bool:
        left_root, right_root = self._class_pair(left_id, right_id)
        return left_root != right_root and (left_root, right_root) in self.distinct_pairs

    def union(self, left_id: str, right_id: str) -> None:
        left_root = self.find(left_id)
        right_root = self.find(right_id)
        if left_root == right_root:
            return
        keep_root, merge_root = (
            (left_root, right_root)
            if left_root <= right_root
            else (right_root, left_root)
        )
        self.parent[merge_root] = keep_root
        normalized: set[tuple[str, str]] = set()
        for left, right in self.distinct_pairs:
            root_left = self.find(left)
            root_right = self.find(right)
            if root_left == root_right:
                continue
            normalized.add(
                (root_left, root_right)
                if root_left <= root_right
                else (root_right, root_left)
            )
        self.distinct_pairs = normalized

    def mark_distinct(self, left_id: str, right_id: str) -> None:
        left_root, right_root = self._class_pair(left_id, right_id)
        if left_root == right_root:
            return
        self.distinct_pairs.add((left_root, right_root))

    def skip_status(
        self,
        left: PathwayRecord,
        right: PathwayRecord,
    ) -> tuple[str, str, bool] | None:
        if self.are_same_class(left.record_id, right.record_id):
            return (
                "inferred_same_class",
                "same_redundancy_class",
                True,
            )
        if self.are_distinct(left.record_id, right.record_id):
            return (
                "inferred_distinct_class",
                "known_distinct_redundancy_classes",
                False,
            )
        return None

    def observe(self, score: SemanticPairScore) -> None:
        if bool(score.is_redundant):
            self.union(score.left_id, score.right_id)
            return
        self.mark_distinct(score.left_id, score.right_id)


def _components_from_edges(
    records: list[PathwayRecord],
    redundant_scores: list[SemanticPairScore],
) -> list[list[PathwayRecord]]:
    parent = {record.record_id: record.record_id for record in records}
    record_by_id = {record.record_id: record for record in records}

    def _find(record_id):
        while parent[record_id] != record_id:
            parent[record_id] = parent[parent[record_id]]
            record_id = parent[record_id]
        return record_id

    def _union(left_id, right_id):
        left_root = _find(left_id)
        right_root = _find(right_id)
        if left_root != right_root:
            parent[right_root] = left_root

    for score in redundant_scores:
        if score.is_redundant:
            _union(score.left_id, score.right_id)

    grouped: dict[str, list[PathwayRecord]] = defaultdict(list)
    for record in records:
        grouped[_find(record.record_id)].append(record_by_id[record.record_id])
    return list(grouped.values())


def _best_basic_representative(records: list[PathwayRecord]) -> PathwayRecord:
    return max(
        records,
        key=lambda record: (record.quality_score, -record.generation_order),
    )


def _best_degree_representative(
    records: list[PathwayRecord],
    redundant_scores: list[SemanticPairScore],
    lambda_degree: float,
) -> PathwayRecord:
    degrees = {record.record_id: 0 for record in records}
    record_ids = set(degrees)
    for score in redundant_scores:
        if not score.is_redundant:
            continue
        if score.left_id in record_ids and score.right_id in record_ids:
            degrees[score.left_id] += 1
            degrees[score.right_id] += 1
    return max(
        records,
        key=lambda record: (
            record.quality_score - (float(lambda_degree) * degrees[record.record_id]),
            -record.generation_order,
        ),
    )


def _score_map_by_left(scores: list[SemanticPairScore]):
    by_left: dict[str, list[SemanticPairScore]] = defaultdict(list)
    for score in scores:
        by_left[score.left_id].append(score)
    return by_left


def _pair_score_to_record_decision(
    record: PathwayRecord,
    score: SemanticPairScore,
    *,
    removal_stage: str,
) -> PathwayRecord:
    return record.with_decision(
        removal_stage=removal_stage,
        matched_record_id=score.right_id
        if score.left_id == record.record_id
        else score.left_id,
        best_cross_depth_score=score.similarity_score
        if removal_stage == "cross_depth"
        else record.best_cross_depth_score,
        similarity_score=score.similarity_score,
        similarity_source=score.similarity_source,
        sts_similarity=score.sts_similarity,
    )


def _remove_redundant_components(
    *,
    retained_by_id: dict[str, PathwayRecord],
    removed_by_id: dict[str, PathwayRecord],
    scores: list[SemanticPairScore],
    removal_stage: str,
    settings: RedundancySettings,
) -> None:
    records = list(retained_by_id.values())
    redundant_scores = [score for score in scores or [] if score.is_redundant]
    for component in _components_from_edges(records, redundant_scores):
        component_ids = {record.record_id for record in component}
        redundant_inside = [
            score
            for score in redundant_scores
            if score.left_id in component_ids and score.right_id in component_ids
        ]
        if len(component) <= 1 or not redundant_inside:
            continue
        if removal_stage == "same_depth":
            representative = _best_degree_representative(
                component,
                redundant_inside,
                settings.lambda_degree,
            )
        else:
            representative = _best_basic_representative(component)
        best_score_by_record = {}
        for score in redundant_inside:
            best_score_by_record[score.left_id] = max(
                best_score_by_record.get(score.left_id, score),
                score,
                key=_score_sort_key,
            )
            best_score_by_record[score.right_id] = max(
                best_score_by_record.get(score.right_id, score),
                score,
                key=_score_sort_key,
            )
        for record in component:
            if record.record_id == representative.record_id:
                continue
            decision_score = best_score_by_record.get(record.record_id)
            removed_record = (
                _pair_score_to_record_decision(
                    record,
                    decision_score,
                    removal_stage=removal_stage,
                )
                if decision_score
                else record.with_decision(removal_stage=removal_stage)
            )
            removed_by_id[record.record_id] = removed_record
            retained_by_id.pop(record.record_id, None)


def _normalise_llm_fail_policy(settings: RedundancySettings) -> str:
    policy = str(settings.llm_adjudicator_fail_policy or "include").strip().lower()
    return "exclude" if policy == "exclude" else "include"


def _similarity_decision_band(
    score: SemanticPairScore,
    settings: RedundancySettings,
) -> str:
    """Return the three-band route for the active semantic decision score."""
    if _is_text_duplicate(score):
        return "above_upper"
    similarity = float(score.similarity_score or 0.0)
    if similarity < float(settings.theta_mu):
        return "below_lower"
    if similarity > float(settings.theta_mu_upper):
        return "above_upper"
    return "classifier"


def _is_classifier_candidate(
    score: SemanticPairScore,
    settings: RedundancySettings,
) -> bool:
    return (
        bool(settings.use_llm_adjudicator)
        and _similarity_decision_band(score, settings) == "classifier"
    )


def _is_automatic_exclusion(
    score: SemanticPairScore,
    settings: RedundancySettings,
) -> bool:
    return (
        (
            ((_is_text_duplicate(score) or bool(settings.use_llm_adjudicator))
             and _similarity_decision_band(score, settings) == "above_upper")
            or (settings.population_qwen_only and not settings.use_llm_adjudicator
                and _semantic_score_is_redundant(score, settings))
        )
        and not bool(score.llm_adjudicated)
        and not str(score.llm_decision or "").strip()
        and not str(score.llm_error or "").strip()
        and not str(score.classifier_request_id or "").strip()
        and int(score.classifier_batch_index or 0) == 0
    )


def _apply_adjudicator_failure(
    scores: list[SemanticPairScore],
    *,
    settings: RedundancySettings,
    error: str,
) -> list[SemanticPairScore]:
    decision = _normalise_llm_fail_policy(settings)
    return [
        replace(
            score,
            is_redundant=(decision == "exclude"),
            llm_decision=decision,
            llm_adjudicated=False,
            llm_error=str(error or "llm_adjudicator_error"),
        )
        for score in scores or []
    ]


def _apply_pair_adjudicator(
    scores: list[SemanticPairScore],
    *,
    settings: RedundancySettings,
    pair_adjudicator: PairAdjudicator | None = None,
    progress_callback=None,
) -> list[SemanticPairScore]:
    """Use the active semantic score as a gate, then adjudicate likely duplicates."""
    if not scores:
        return []
    if not bool(settings.use_llm_adjudicator):
        return list(scores)

    original_scores, gated_scores, eligible_scores, eligible_positions = (
        _prepare_pair_adjudication(scores, settings=settings)
    )

    if not eligible_scores or pair_adjudicator is None:
        return gated_scores

    _notify_progress(
        progress_callback,
        "LLM inclusion/exclusion",
        processed=0,
        total=len(eligible_scores),
    )
    try:
        adjudicated_scores = list(pair_adjudicator.adjudicate(eligible_scores) or [])
    except Exception as exc:
        adjudicated_scores = _apply_adjudicator_failure(
            eligible_scores,
            settings=settings,
            error=str(exc) or "llm_adjudicator_error",
        )

    adjudicated_scores = _complete_adjudicator_results(
        adjudicated_scores,
        eligible_scores,
        settings=settings,
    )
    _notify_progress(
        progress_callback,
        "LLM inclusion/exclusion",
        increment=len(eligible_scores),
        total=len(eligible_scores),
    )
    return _restore_adjudicated_scores(
        original_scores,
        gated_scores,
        eligible_positions,
        adjudicated_scores,
    )


def _prepare_pair_adjudication(
    scores: list[SemanticPairScore],
    *,
    settings: RedundancySettings,
):
    original_scores = list(scores or [])
    if not bool(settings.use_llm_adjudicator):
        return original_scores, list(original_scores), [], []
    gated_scores: list[SemanticPairScore] = []
    eligible_scores: list[SemanticPairScore] = []
    eligible_positions: list[int] = []

    for position, score in enumerate(original_scores):
        band = _similarity_decision_band(score, settings)
        if band == "below_lower":
            gated_scores.append(
                replace(
                    score,
                    is_redundant=False,
                    llm_decision="",
                    llm_adjudicated=False,
                    llm_error="",
                    classifier_request_id="",
                    classifier_batch_index=0,
                    classifier_batch_position=0,
                    classifier_batch_size=0,
                    classifier_attempt_count=0,
                )
            )
            continue
        if band == "above_upper":
            gated_scores.append(
                replace(
                    score,
                    is_redundant=True,
                    llm_decision="",
                    llm_adjudicated=False,
                    llm_error="",
                    classifier_request_id="",
                    classifier_batch_index=0,
                    classifier_batch_position=0,
                    classifier_batch_size=0,
                    classifier_attempt_count=0,
                )
            )
            continue
        gated_scores.append(score)
        eligible_scores.append(score)
        eligible_positions.append(position)

    return original_scores, gated_scores, eligible_scores, eligible_positions


def _complete_adjudicator_results(
    adjudicated_scores,
    eligible_scores,
    *,
    settings,
):
    adjudicated_scores = list(adjudicated_scores or [])
    if len(adjudicated_scores) < len(eligible_scores):
        missing_scores = eligible_scores[len(adjudicated_scores):]
        adjudicated_scores.extend(
            _apply_adjudicator_failure(
                missing_scores,
                settings=settings,
                error="llm_adjudicator_missing_decision",
            )
        )
    return adjudicated_scores[:len(eligible_scores)]


def _restore_adjudicated_scores(
    original_scores,
    gated_scores,
    eligible_positions,
    adjudicated_scores,
):
    for position, adjudicated_score in zip(eligible_positions, adjudicated_scores):
        gated_scores[position] = adjudicated_score
    return gated_scores


def _apply_pooled_pair_adjudicator(
    score_groups,
    *,
    settings: RedundancySettings,
    pair_adjudicator: PairAdjudicator | None,
):
    """Pool compatible agent-local candidates and restore each group in place."""
    prepared_groups = []
    envelopes: list[ClassifierCandidateEnvelope] = []
    for group in score_groups:
        original, gated, eligible, positions = _prepare_pair_adjudication(
            group.get("scores", []),
            settings=settings,
        )
        prepared_groups.append((group, original, gated, eligible, positions))
        _notify_progress(
            group.get("progress_callback"),
            "LLM inclusion/exclusion",
            processed=0,
            total=len(eligible),
        )
        for local_position, score in enumerate(eligible):
            envelopes.append(
                ClassifierCandidateEnvelope(
                    profile_index=int(group.get("profile_index", 0) or 0),
                    agent_id=str(group.get("agent_id", "") or ""),
                    audit_scope=str(group.get("audit_scope", "") or ""),
                    depth=(
                        None
                        if group.get("depth") is None
                        else int(group.get("depth"))
                    ),
                    stage=str(group.get("stage", score.stage) or score.stage),
                    local_position=local_position,
                    score=score,
                )
            )

    compatibility_keys = {
        (envelope.audit_scope, envelope.depth, envelope.stage)
        for envelope in envelopes
    }
    if len(compatibility_keys) > 1:
        raise ValueError(
            "Pooled classifier candidates crossed an audit scope, depth, or "
            f"stage barrier: {sorted(compatibility_keys, key=str)}"
        )

    adjudicated_flat = [envelope.score for envelope in envelopes]
    if envelopes and pair_adjudicator is not None:
        try:
            adjudicated_flat = list(
                pair_adjudicator.adjudicate(adjudicated_flat) or []
            )
        except Exception as exc:
            adjudicated_flat = _apply_adjudicator_failure(
                adjudicated_flat,
                settings=settings,
                error=str(exc) or "llm_adjudicator_error",
            )
        adjudicated_flat = _complete_adjudicator_results(
            adjudicated_flat,
            [envelope.score for envelope in envelopes],
            settings=settings,
        )

    adjudicated_by_origin = {
        (envelope.profile_index, envelope.local_position): score
        for envelope, score in zip(envelopes, adjudicated_flat)
    }
    restored_groups = []
    for group, original, gated, eligible, positions in prepared_groups:
        profile_index = int(group.get("profile_index", 0) or 0)
        group_results = [
            adjudicated_by_origin[(profile_index, local_position)]
            for local_position in range(len(eligible))
        ]
        restored_groups.append(
            _restore_adjudicated_scores(
                original,
                gated,
                positions,
                group_results,
            )
        )
        _notify_progress(
            group.get("progress_callback"),
            "LLM inclusion/exclusion",
            increment=len(eligible),
            total=len(eligible),
        )
    return restored_groups


def _is_text_duplicate(score):
    return (score.similarity_source == TEXT_DUPLICATE_SOURCE
            and math.isfinite(float(score.similarity_score))
            and 0.95 <= score.similarity_score <= 1.0)


def _semantic_score_is_redundant(
    score: SemanticPairScore,
    settings: RedundancySettings,
) -> bool:
    """Apply the active semantic-removal boundary to one unreviewed score."""
    if _is_text_duplicate(score):
        return True
    similarity = float(score.similarity_score or 0.0)
    if settings.population_qwen_only and not settings.use_llm_adjudicator:
        return similarity > float(settings.theta_mu_upper)
    return similarity >= float(settings.theta_mu)


def embedding_window_limits(settings):
    """Bound the CPU pair window separately from each network request."""
    parallel = int(settings.bi_encoder_parallel_requests or 1)
    return (max(2, int(settings.bi_encoder_batch_size or 2) * parallel),
            PAIR_BATCH_LIMIT * parallel)


def _score_prefiltered_pairs(scorer, pairs, *, stage, settings):
    """Resolve textual duplicates before bounded Qwen work, preserving pair order."""
    results = []
    pending = []
    unresolved = []
    positions = []
    texts = set()
    cache = None
    text_limit, pair_limit = embedding_window_limits(settings)

    def flush():
        if unresolved:
            warm = getattr(scorer, "warm_embeddings", None)
            if callable(warm):
                warm(list(dict.fromkeys(r.reasoning for pair in unresolved for r in pair)), settings=settings)
            scored = list(scorer.score_pairs(unresolved, stage=stage, settings=settings) or [])
            if len(scored) != len(unresolved):
                raise CalibrationReviewError("Incomplete similarity review. Retry the depth review.")
            for pair, position, score in zip(unresolved, positions, scored):
                if (score.left_id, score.right_id) != (pair[0].record_id, pair[1].record_id):
                    raise CalibrationReviewError("Similarity review pair order mismatch. Retry the depth review.")
                pending[position] = score
        results.extend(pending)
        pending.clear()
        unresolved.clear()
        positions.clear()
        texts.clear()

    for left, right in pairs:
        if str(left.agent_id) != str(right.agent_id):
            raise ValueError("Algorithm 2 cannot score cross-profile pairs")
        if cache is None:
            cache = AgentTextCache(left.agent_id)
        if cache.agent_id != str(left.agent_id):
            raise ValueError("Text duplicate review must remain agent-local")
        eligible = (bool(set(left.group).intersection(right.group))
                    and (settings.analyze_within_group or left.group != right.group))
        similarity = (duplicate_similarity(cache.prepare(left.agent_id, left.reasoning),
                                           cache.prepare(right.agent_id, right.reasoning))
                      if eligible else None)
        additions = {left.reasoning, right.reasoning} - texts if similarity is None else set()
        if pending and (len(pending) >= pair_limit or len(texts) + len(additions) > text_limit):
            flush()
        if similarity is not None:
            pending.append(_make_pair_score(left, right, stage=stage, settings=settings,
                           similarity_score=similarity, similarity_source=TEXT_DUPLICATE_SOURCE,
                           is_redundant=True))
        else:
            positions.append(len(pending))
            pending.append(None)
            unresolved.append((left, right))
            texts.update((left.reasoning, right.reasoning))
    flush()
    return results


def _score_pairs_with_adjudicator(
    scorer: SemanticScorer,
    pairs: list[tuple[PathwayRecord, PathwayRecord]],
    *,
    stage: str,
    settings: RedundancySettings,
    pair_adjudicator: PairAdjudicator | None,
    progress_callback=None,
) -> list[SemanticPairScore]:
    cross_profile_pairs = [
        (left.record_id, right.record_id)
        for left, right in pairs
        if str(left.agent_id) != str(right.agent_id)
    ]
    if cross_profile_pairs:
        raise ValueError(
            "Algorithm 2 cannot score cross-profile pairs: "
            f"{cross_profile_pairs[:3]}"
        )
    if pairs:
        _notify_progress(
            progress_callback,
            "bi-encoder",
            processed=0,
            total=len(pairs),
        )
    scores = _score_prefiltered_pairs(
        scorer, pairs,
        stage=stage,
        settings=settings,
    )
    if settings.depth_stop_rule == NOVELTY_DEPTH_STOP_RULE:
        scores = list(scores or [])
        if len(scores) != len(pairs):
            raise CalibrationReviewError("Incomplete similarity review. Retry the depth review.")
        for (left, right), score in zip(pairs, scores):
            if ((score.left_id, score.right_id) != (left.record_id, right.record_id)
                    or not math.isfinite(float(score.similarity_score))
                    or not 0 <= score.similarity_score <= 1
                    or score.similarity_source == "lexical_fallback"):
                raise CalibrationReviewError("Invalid or fallback similarity review. Retry the depth review.")
    if scores:
        _notify_progress(
            progress_callback,
            "bi-encoder",
            increment=len(scores),
            total=len(scores),
        )
    sts_count = sum(1 for score in scores or [] if bool(score.sts_evaluated))
    if sts_count:
        _notify_progress(
            progress_callback,
            "STS cross-encoder",
            increment=sts_count,
            total=sts_count,
        )
    scores = _apply_pair_adjudicator(
        scores,
        settings=settings,
        pair_adjudicator=pair_adjudicator,
        progress_callback=progress_callback,
    )
    return [
        replace(
            score,
            comparison_status=str(score.comparison_status or "evaluated"),
        )
        for score in scores
    ]


def _scorer_cache_metrics(scorer: SemanticScorer) -> dict:
    cache_metrics = getattr(scorer, "cache_metrics", None)
    if callable(cache_metrics):
        try:
            return dict(cache_metrics() or {})
        except Exception:
            return {}
    return {}


def _add_classifier_participation_metrics(metrics, scores):
    """Add non-additive per-agent participation metrics for pooled batches."""
    batches = defaultdict(list)
    for score in scores or []:
        batch_index = int(getattr(score, "classifier_batch_index", 0) or 0)
        if batch_index > 0:
            batches[batch_index].append(score)
    ordered_indices = sorted(batches)
    if not ordered_indices:
        metrics.setdefault("classifier_batch_participation_count", 0)
        metrics.setdefault("classifier_http_attempt_count", 0)
        return metrics
    metrics.update({
        "classifier_batch_participation_count": len(ordered_indices),
        "classifier_request_count": len(ordered_indices),
        "classifier_request_count_scope": "agent_batch_participation_non_additive",
        "classifier_batch_sizes": [
            max(
                int(getattr(score, "classifier_batch_size", 0) or 0)
                for score in batches[index]
            )
            for index in ordered_indices
        ],
        "classifier_http_attempt_count": sum(
            max(
                int(getattr(score, "classifier_attempt_count", 0) or 0)
                for score in batches[index]
            )
            for index in ordered_indices
        ),
    })
    return metrics


def _build_depth_metrics(
    *,
    raw_records: list[PathwayRecord],
    retained_records: list[PathwayRecord],
    removed_records: list[PathwayRecord],
    all_pair_scores: list[SemanticPairScore],
    cross_scores: list[SemanticPairScore],
    scorer: SemanticScorer,
    settings: RedundancySettings,
) -> dict:
    raw_count = len(raw_records)
    retained_count = len(retained_records)
    removal_counts = defaultdict(int)
    for record in removed_records:
        removal_counts[record.removal_stage] += 1

    evaluated_scores = [
        score
        for score in all_pair_scores
        if str(score.comparison_status or "evaluated") == "evaluated"
    ]
    inferred_scores = [
        score
        for score in all_pair_scores
        if str(score.comparison_status or "").startswith("inferred_")
    ]
    pruned_scores = [
        score
        for score in all_pair_scores
        if str(score.comparison_status or "") == "pruned_after_removal"
    ]
    sts_scores = [
        float(score.sts_similarity)
        for score in all_pair_scores
        if bool(score.sts_evaluated)
    ]
    similarity_scores = [
        float(score.similarity_score)
        for score in all_pair_scores
        if str(score.comparison_status or "evaluated") == "evaluated"
    ]
    cross_similarity_scores = [
        float(score.similarity_score)
        for score in cross_scores
        if str(score.comparison_status or "evaluated") == "evaluated"
    ]
    bi_encoder_scores = [
        float(score.bi_encoder_similarity)
        for score in all_pair_scores
        if score.bi_encoder_gate_decision
        in {
            "primary_score",
            "below_threshold:keep_skip_sts",
            "at_or_above_threshold:send_to_sts",
        }
    ]
    metrics = {
        "raw_count": raw_count,
        "retained_count": retained_count,
        "removed_count": len(removed_records),
        "same_group_removed": int(removal_counts.get("same_group", 0)),
        "cross_depth_removed": int(removal_counts.get("cross_depth", 0)),
        "same_depth_removed": int(removal_counts.get("same_depth", 0)),
        "pair_score_count": len(all_pair_scores),
        "eligible_pair_count": len(all_pair_scores),
        "evaluated_pair_count": len(evaluated_scores),
        "inferred_pair_count": len(inferred_scores),
        "pruned_after_removal_count": len(pruned_scores),
        "sts_evaluated_count": sum(
            1 for score in all_pair_scores if bool(score.sts_evaluated)
        ),
        "bi_encoder_primary_count": sum(
            1
            for score in all_pair_scores
            if score.bi_encoder_gate_decision == "primary_score"
        ),
        "bi_encoder_skipped_count": sum(
            1
            for score in all_pair_scores
            if score.bi_encoder_gate_decision == "below_threshold:keep_skip_sts"
        ),
        "bi_encoder_passed_count": sum(
            1
            for score in all_pair_scores
            if score.bi_encoder_gate_decision == "at_or_above_threshold:send_to_sts"
        ),
        "mean_bi_encoder_similarity": (
            sum(bi_encoder_scores) / len(bi_encoder_scores)
            if bi_encoder_scores
            else 0.0
        ),
        "max_bi_encoder_similarity": max(bi_encoder_scores, default=0.0),
        "llm_adjudicated_count": sum(
            1 for score in all_pair_scores if score.llm_adjudicated
        ),
        "llm_exclude_count": sum(
            1 for score in all_pair_scores if score.llm_decision == "exclude"
        ),
        "llm_error_count": sum(
            1 for score in all_pair_scores if str(score.llm_error or "").strip()
        ),
        "below_threshold_pair_count": sum(
            _similarity_decision_band(score, settings) == "below_lower"
            for score in evaluated_scores
        ),
        "classifier_candidate_count": sum(
            _is_classifier_candidate(score, settings)
            for score in evaluated_scores
        ),
        "automatic_exclusion_pair_count": sum(
            _is_automatic_exclusion(score, settings)
            for score in evaluated_scores
        ),
        "red_rate": 1.0 - (retained_count / raw_count) if raw_count else 0.0,
        "red_rate_same_group": (
            removal_counts.get("same_group", 0) / raw_count if raw_count else 0.0
        ),
        "red_rate_cross_depth": (
            removal_counts.get("cross_depth", 0) / raw_count if raw_count else 0.0
        ),
        "red_rate_same_depth": (
            removal_counts.get("same_depth", 0) / raw_count if raw_count else 0.0
        ),
        "k_rate": retained_count / raw_count if raw_count else 0.0,
        "max_similarity_score": max(similarity_scores, default=0.0),
        "max_sts_similarity": max(sts_scores, default=0.0),
        "max_cross_depth_score": max(cross_similarity_scores, default=0.0),
    }
    metrics.update(_scorer_cache_metrics(scorer))
    return metrics


def _score_one_pair(
    scorer: SemanticScorer,
    left: PathwayRecord,
    right: PathwayRecord,
    *,
    stage: str,
    settings: RedundancySettings,
    pair_adjudicator: PairAdjudicator | None,
    progress_callback=None,
) -> SemanticPairScore:
    scores = _score_pairs_with_adjudicator(
        scorer,
        [(left, right)],
        stage=stage,
        settings=settings,
        pair_adjudicator=pair_adjudicator,
        progress_callback=progress_callback,
    )
    if scores:
        return scores[0]
    return _inferred_pair_score(
        left,
        right,
        stage=stage,
        comparison_status="pruned_after_removal",
        skip_reason="scorer_returned_no_score",
        is_redundant=False,
    )


def _evaluate_depth_redundancy_full_audit(
    *,
    agent_id,
    current_items: list[dict],
    lower_retained_records: list[PathwayRecord],
    depth: int,
    settings: RedundancySettings,
    scorer: SemanticScorer,
    pair_adjudicator: PairAdjudicator | None = None,
    progress_callback=None,
) -> DepthRedundancyResult:
    """Run the ordered Algorithm 2 elimination game for one agent/depth."""
    raw_records = flatten_pathway_items(
        current_items,
        agent_id=agent_id,
        depth=int(depth),
        max_reasonings_per_group=settings.max_reasonings_per_group,
    )
    removed_by_id: dict[str, PathwayRecord] = {}
    retained_by_id = {record.record_id: record for record in raw_records}
    all_pair_scores: list[SemanticPairScore] = []

    same_group_pairs = (
        _candidate_same_group_pairs(list(retained_by_id.values()))
        if settings.analyze_within_group
        else []
    )
    # Full audit deliberately submits the complete stage-level pair list here.
    # The shared adjudication pipeline gates threshold-crossing scores, then the
    # LLM adjudicator chunks them by llm_prompt_batch_size. Keeping this call at
    # stage scope prevents one-request-per-pair regressions without mixing
    # agents or changing the ordered elimination stages.
    same_group_scores = (
        _score_pairs_with_adjudicator(
            scorer,
            same_group_pairs,
            stage="same_group",
            settings=settings,
            pair_adjudicator=pair_adjudicator,
            progress_callback=progress_callback,
        )
        if same_group_pairs
        else []
    )
    all_pair_scores.extend(same_group_scores)
    for component in _components_from_edges(
        list(retained_by_id.values()),
        [score for score in same_group_scores if score.is_redundant],
    ):
        redundant_inside = [
            score
            for score in same_group_scores
            if score.left_id in {record.record_id for record in component}
            and score.right_id in {record.record_id for record in component}
            and score.is_redundant
        ]
        if len(component) <= 1 or not redundant_inside:
            continue
        representative = _best_basic_representative(component)
        best_score_by_record = {}
        for score in redundant_inside:
            best_score_by_record[score.left_id] = max(
                best_score_by_record.get(score.left_id, score),
                score,
                key=_score_sort_key,
            )
            best_score_by_record[score.right_id] = max(
                best_score_by_record.get(score.right_id, score),
                score,
                key=_score_sort_key,
            )
        for record in component:
            if record.record_id == representative.record_id:
                continue
            decision_score = best_score_by_record.get(record.record_id)
            removed_record = (
                _pair_score_to_record_decision(
                    record,
                    decision_score,
                    removal_stage="same_group",
                )
                if decision_score
                else record.with_decision(removal_stage="same_group")
            )
            removed_by_id[record.record_id] = removed_record
            retained_by_id.pop(record.record_id, None)

    cross_pairs = _candidate_cross_depth_pairs(
        list(retained_by_id.values()),
        lower_retained_records or [],
    )
    cross_scores = (
        _score_pairs_with_adjudicator(
            scorer,
            cross_pairs,
            stage="cross_depth",
            settings=settings,
            pair_adjudicator=pair_adjudicator,
            progress_callback=progress_callback,
        )
        if cross_pairs
        else []
    )
    all_pair_scores.extend(cross_scores)
    cross_scores_by_current = _score_map_by_left(cross_scores)
    for record in list(retained_by_id.values()):
        candidate_scores = cross_scores_by_current.get(record.record_id, [])
        if not candidate_scores:
            continue
        best_score = max(candidate_scores, key=_score_sort_key)
        retained_by_id[record.record_id] = record.with_decision(
            removal_stage="kept",
            matched_record_id=best_score.right_id,
            best_cross_depth_score=best_score.similarity_score,
            similarity_score=best_score.similarity_score,
            similarity_source=best_score.similarity_source,
            sts_similarity=best_score.sts_similarity,
        )
        redundant_scores = [
            score for score in candidate_scores if score.is_redundant
        ]
        if not redundant_scores:
            continue
        removal_score = max(redundant_scores, key=_score_sort_key)
        removed_by_id[record.record_id] = _pair_score_to_record_decision(
            record,
            removal_score,
            removal_stage="cross_depth",
        )
        retained_by_id.pop(record.record_id, None)

    same_depth_pairs = _candidate_same_depth_overlap_pairs(list(retained_by_id.values()))
    same_depth_scores = (
        _score_pairs_with_adjudicator(
            scorer,
            same_depth_pairs,
            stage="same_depth",
            settings=settings,
            pair_adjudicator=pair_adjudicator,
            progress_callback=progress_callback,
        )
        if same_depth_pairs
        else []
    )
    all_pair_scores.extend(same_depth_scores)
    for component in _components_from_edges(
        list(retained_by_id.values()),
        [score for score in same_depth_scores if score.is_redundant],
    ):
        redundant_inside = [
            score
            for score in same_depth_scores
            if score.left_id in {record.record_id for record in component}
            and score.right_id in {record.record_id for record in component}
            and score.is_redundant
        ]
        if len(component) <= 1 or not redundant_inside:
            continue
        representative = _best_degree_representative(
            component,
            redundant_inside,
            settings.lambda_degree,
        )
        best_score_by_record = {}
        for score in redundant_inside:
            best_score_by_record[score.left_id] = max(
                best_score_by_record.get(score.left_id, score),
                score,
                key=_score_sort_key,
            )
            best_score_by_record[score.right_id] = max(
                best_score_by_record.get(score.right_id, score),
                score,
                key=_score_sort_key,
            )
        for record in component:
            if record.record_id == representative.record_id:
                continue
            decision_score = best_score_by_record.get(record.record_id)
            removed_record = (
                _pair_score_to_record_decision(
                    record,
                    decision_score,
                    removal_stage="same_depth",
                )
                if decision_score
                else record.with_decision(removal_stage="same_depth")
            )
            removed_by_id[record.record_id] = removed_record
            retained_by_id.pop(record.record_id, None)

    retained_records = sorted(
        retained_by_id.values(),
        key=lambda record: record.generation_order,
    )
    removed_records = sorted(
        removed_by_id.values(),
        key=lambda record: record.generation_order,
    )
    retained_items = rebuild_items_from_records(current_items, retained_records)
    metrics = _build_depth_metrics(
        raw_records=raw_records,
        retained_records=retained_records,
        removed_records=removed_records,
        all_pair_scores=all_pair_scores,
        cross_scores=cross_scores,
        scorer=scorer,
        settings=settings,
    )
    return DepthRedundancyResult(
        agent_id=str(agent_id),
        depth=int(depth),
        raw_records=raw_records,
        retained_records=retained_records,
        removed_records=removed_records,
        pair_scores=all_pair_scores,
        retained_items=retained_items,
        metrics=metrics,
    )


def _build_depth_full_audit_state(job, settings):
    profile_index = int(job.get("profile_index", 0) or 0)
    agent_id = str(job.get("agent_id", profile_index))
    depth = int(job.get("depth", 0) or 0)
    current_items = list(job.get("current_items", []) or [])
    raw_records = flatten_pathway_items(
        current_items,
        agent_id=agent_id,
        depth=depth,
        max_reasonings_per_group=settings.max_reasonings_per_group,
    )
    return _DepthFullAuditState(
        profile_index=profile_index,
        agent_id=agent_id,
        current_items=current_items,
        lower_records=list(job.get("lower_retained_records", []) or []),
        depth=depth,
        raw_records=raw_records,
        retained_by_id={record.record_id: record for record in raw_records},
        removed_by_id={},
        all_pair_scores=[],
        cross_scores=[],
        progress_callback=job.get("progress_callback"),
    )


def _depth_full_audit_stage_pairs(state, stage, settings):
    retained = list(state.retained_by_id.values())
    if stage == "same_group":
        return (
            _candidate_same_group_pairs(retained)
            if settings.analyze_within_group
            else []
        )
    if stage == "cross_depth":
        return _candidate_cross_depth_pairs(retained, state.lower_records)
    if stage == "same_depth":
        return _candidate_same_depth_overlap_pairs(retained)
    raise ValueError(f"Unknown full-audit stage: {stage}")


def _apply_depth_full_audit_stage(state, stage, scores, settings):
    state.all_pair_scores.extend(scores)
    if stage == "same_group":
        _remove_redundant_components(
            retained_by_id=state.retained_by_id,
            removed_by_id=state.removed_by_id,
            scores=scores,
            removal_stage="same_group",
            settings=settings,
        )
        return
    if stage == "same_depth":
        _remove_redundant_components(
            retained_by_id=state.retained_by_id,
            removed_by_id=state.removed_by_id,
            scores=scores,
            removal_stage="same_depth",
            settings=settings,
        )
        return

    state.cross_scores.extend(scores)
    cross_scores_by_current = _score_map_by_left(scores)
    for record in list(state.retained_by_id.values()):
        candidate_scores = cross_scores_by_current.get(record.record_id, [])
        if not candidate_scores:
            continue
        best_score = max(candidate_scores, key=_score_sort_key)
        state.retained_by_id[record.record_id] = record.with_decision(
            removal_stage="kept",
            matched_record_id=best_score.right_id,
            best_cross_depth_score=best_score.similarity_score,
            similarity_score=best_score.similarity_score,
            similarity_source=best_score.similarity_source,
            sts_similarity=best_score.sts_similarity,
        )
        redundant_scores = [score for score in candidate_scores if score.is_redundant]
        if not redundant_scores:
            continue
        removal_score = max(redundant_scores, key=_score_sort_key)
        state.removed_by_id[record.record_id] = _pair_score_to_record_decision(
            record,
            removal_score,
            removal_stage="cross_depth",
        )
        state.retained_by_id.pop(record.record_id, None)


def _finalize_depth_full_audit_state(state, scorer, settings):
    retained_records = sorted(
        state.retained_by_id.values(),
        key=lambda record: record.generation_order,
    )
    removed_records = sorted(
        state.removed_by_id.values(),
        key=lambda record: record.generation_order,
    )
    retained_items = rebuild_items_from_records(state.current_items, retained_records)
    metrics = _build_depth_metrics(
        raw_records=state.raw_records,
        retained_records=retained_records,
        removed_records=removed_records,
        all_pair_scores=state.all_pair_scores,
        cross_scores=state.cross_scores,
        scorer=scorer,
        settings=settings,
    )
    _add_classifier_participation_metrics(metrics, state.all_pair_scores)
    return DepthRedundancyResult(
        agent_id=state.agent_id,
        depth=state.depth,
        raw_records=state.raw_records,
        retained_records=retained_records,
        removed_records=removed_records,
        pair_scores=state.all_pair_scores,
        retained_items=retained_items,
        metrics=metrics,
    )


def evaluate_depth_redundancy_full_audit_cohort(
    *,
    jobs: list[dict],
    settings: RedundancySettings,
    scorer: SemanticScorer,
    pair_adjudicator: PairAdjudicator,
) -> list[DepthRedundancyResult]:
    """Evaluate compatible agents through deterministic cohort stage barriers."""
    effective_settings = replace(settings, comparison_mode="full_audit")
    states = [
        _build_depth_full_audit_state(job, effective_settings)
        for job in sorted(
            list(jobs or []),
            key=lambda item: int(item.get("profile_index", 0) or 0),
        )
    ]
    stages = ["cross_depth", "same_depth"]
    if effective_settings.analyze_within_group:
        stages.insert(0, "same_group")
    for stage in stages:
        score_groups = []
        for state in states:
            pairs = _depth_full_audit_stage_pairs(
                state,
                stage,
                effective_settings,
            )
            scores = (
                _score_pairs_with_adjudicator(
                    scorer,
                    pairs,
                    stage=stage,
                    settings=effective_settings,
                    pair_adjudicator=None,
                    progress_callback=state.progress_callback,
                )
                if pairs
                else []
            )
            score_groups.append({
                "profile_index": state.profile_index,
                "agent_id": state.agent_id,
                "audit_scope": "calibration_depth_gate",
                "depth": state.depth,
                "stage": stage,
                "scores": scores,
                "progress_callback": state.progress_callback,
            })
        restored_groups = _apply_pooled_pair_adjudicator(
            score_groups,
            settings=effective_settings,
            pair_adjudicator=pair_adjudicator,
        )
        for state, restored_scores in zip(states, restored_groups):
            _apply_depth_full_audit_stage(
                state,
                stage,
                restored_scores,
                effective_settings,
            )
    return [
        _finalize_depth_full_audit_state(state, scorer, effective_settings)
        for state in states
    ]


def _evaluate_depth_redundancy_aggressive(
    *,
    agent_id,
    current_items: list[dict],
    lower_retained_records: list[PathwayRecord],
    depth: int,
    settings: RedundancySettings,
    scorer: SemanticScorer,
    pair_adjudicator: PairAdjudicator | None = None,
    progress_callback=None,
) -> DepthRedundancyResult:
    """Run Algorithm 2 with class-level pruning and early-stop comparisons."""
    raw_records = flatten_pathway_items(
        current_items,
        agent_id=agent_id,
        depth=int(depth),
        max_reasonings_per_group=settings.max_reasonings_per_group,
    )
    lower_records = list(lower_retained_records or [])
    planner = _ComparisonPlanner(raw_records + lower_records)
    removed_by_id: dict[str, PathwayRecord] = {}
    retained_by_id = {record.record_id: record for record in raw_records}
    all_pair_scores: list[SemanticPairScore] = []

    same_group_scores: list[SemanticPairScore] = []
    same_group_pairs = (
        _candidate_same_group_pairs_pruning_order(list(retained_by_id.values()))
        if settings.analyze_within_group
        else []
    )
    for left, right in same_group_pairs:
        skip = planner.skip_status(left, right)
        if skip:
            status, reason, is_redundant = skip
            score = _inferred_pair_score(
                left,
                right,
                stage="same_group",
                comparison_status=status,
                skip_reason=reason,
                is_redundant=is_redundant,
            )
        else:
            score = _score_one_pair(
                scorer,
                left,
                right,
                stage="same_group",
                settings=settings,
                pair_adjudicator=pair_adjudicator,
                progress_callback=progress_callback,
            )
            planner.observe(score)
        same_group_scores.append(score)
        all_pair_scores.append(score)

    _remove_redundant_components(
        retained_by_id=retained_by_id,
        removed_by_id=removed_by_id,
        scores=same_group_scores,
        removal_stage="same_group",
        settings=settings,
    )

    cross_scores: list[SemanticPairScore] = []
    for record in sorted(
        list(retained_by_id.values()),
        key=lambda row: (row.generation_order, row.record_id),
    ):
        candidates = _ordered_cross_depth_candidates(record, lower_records)
        candidate_scores: list[SemanticPairScore] = []
        removal_score: SemanticPairScore | None = None
        for candidate_index, lower in enumerate(candidates):
            skip = planner.skip_status(record, lower)
            if skip:
                status, reason, is_redundant = skip
                score = _inferred_pair_score(
                    record,
                    lower,
                    stage="cross_depth",
                    comparison_status=status,
                    skip_reason=reason,
                    is_redundant=is_redundant,
                )
            else:
                score = _score_one_pair(
                    scorer,
                    record,
                    lower,
                    stage="cross_depth",
                    settings=settings,
                    pair_adjudicator=pair_adjudicator,
                    progress_callback=progress_callback,
                )
                planner.observe(score)
            candidate_scores.append(score)
            cross_scores.append(score)
            all_pair_scores.append(score)

            if score.is_redundant:
                removal_score = score
                for pruned_lower in candidates[candidate_index + 1:]:
                    pruned_score = _inferred_pair_score(
                        record,
                        pruned_lower,
                        stage="cross_depth",
                        comparison_status="pruned_after_removal",
                        skip_reason="current_record_removed_by_earlier_lower_match",
                        is_redundant=False,
                    )
                    cross_scores.append(pruned_score)
                    all_pair_scores.append(pruned_score)
                break

        if candidate_scores:
            best_score = max(candidate_scores, key=_score_sort_key)
            if record.record_id in retained_by_id:
                retained_by_id[record.record_id] = record.with_decision(
                    removal_stage="kept",
                    matched_record_id=best_score.right_id,
                    best_cross_depth_score=best_score.similarity_score,
                    similarity_score=best_score.similarity_score,
                    similarity_source=best_score.similarity_source,
                    sts_similarity=best_score.sts_similarity,
                )
        if removal_score is None:
            continue
        removed_by_id[record.record_id] = _pair_score_to_record_decision(
            record,
            removal_score,
            removal_stage="cross_depth",
        )
        retained_by_id.pop(record.record_id, None)

    same_depth_scores: list[SemanticPairScore] = []
    for left, right in _candidate_same_depth_overlap_pairs_indexed(
        list(retained_by_id.values())
    ):
        skip = planner.skip_status(left, right)
        if skip:
            status, reason, is_redundant = skip
            score = _inferred_pair_score(
                left,
                right,
                stage="same_depth",
                comparison_status=status,
                skip_reason=reason,
                is_redundant=is_redundant,
            )
        else:
            score = _score_one_pair(
                scorer,
                left,
                right,
                stage="same_depth",
                settings=settings,
                pair_adjudicator=pair_adjudicator,
                progress_callback=progress_callback,
            )
            planner.observe(score)
        same_depth_scores.append(score)
        all_pair_scores.append(score)

    _remove_redundant_components(
        retained_by_id=retained_by_id,
        removed_by_id=removed_by_id,
        scores=same_depth_scores,
        removal_stage="same_depth",
        settings=settings,
    )

    retained_records = sorted(
        retained_by_id.values(),
        key=lambda record: record.generation_order,
    )
    removed_records = sorted(
        removed_by_id.values(),
        key=lambda record: record.generation_order,
    )
    retained_items = rebuild_items_from_records(current_items, retained_records)
    metrics = _build_depth_metrics(
        raw_records=raw_records,
        retained_records=retained_records,
        removed_records=removed_records,
        all_pair_scores=all_pair_scores,
        cross_scores=cross_scores,
        scorer=scorer,
        settings=settings,
    )
    return DepthRedundancyResult(
        agent_id=str(agent_id),
        depth=int(depth),
        raw_records=raw_records,
        retained_records=retained_records,
        removed_records=removed_records,
        pair_scores=all_pair_scores,
        retained_items=retained_items,
        metrics=metrics,
    )


def _candidate_flat_full_audit_pairs(records, *, analyze_within_group=False):
    """Stable existing pair order with O(records + variable memberships) storage."""
    records = tuple(records or [])
    positions_by_variable = defaultdict(list)
    for position, record in enumerate(records):
        for variable in record.group:
            positions_by_variable[variable].append(position)
    ordered = sorted(range(len(records)), key=lambda i: (records[i].generation_order, records[i].record_id))

    def eligible(i, j):
        return (i < j and (analyze_within_group or records[i].group != records[j].group)
                and bool(set(records[i].group).intersection(records[j].group)))

    def generate():
        if len({record.generation_order for record in records}) != len(records):
            # Preserve the old sort key even for noncanonical equal-order callers.
            groups = [list(group) for _, group in groupby(ordered, key=lambda i: records[i].generation_order)]
            for left_group in groups:
                for right_group in groups:
                    for i in left_group:
                        for j in right_group:
                            if eligible(i, j):
                                yield records[i], records[j]
            return
        for i in ordered:
            candidates = {j for variable in records[i].group
                          for j in positions_by_variable[variable] if j > i}
            for j in sorted(candidates, key=lambda j: (records[j].generation_order, records[j].record_id)):
                if analyze_within_group or records[i].group != records[j].group:
                    yield records[i], records[j]
    return PairStream(generate)


def _flat_pair_metadata(
    left: PathwayRecord,
    right: PathwayRecord,
) -> tuple[str, tuple[str, ...]]:
    shared_variables = tuple(sorted(set(left.group).intersection(right.group)))
    if left.group == right.group:
        relation = "same_group"
    elif left.depth != right.depth:
        relation = "cross_depth"
    else:
        relation = "same_depth_overlap"
    return relation, shared_variables


def _flat_full_audit_metrics(
    *,
    raw_records: list[PathwayRecord],
    retained_records: list[PathwayRecord],
    removed_records: list[PathwayRecord],
    pair_scores: list[SemanticPairScore],
    settings: RedundancySettings,
) -> dict:
    candidate_scores = [
        score
        for score in pair_scores
        if _is_classifier_candidate(score, settings)
    ]
    automatic_scores = [
        score
        for score in pair_scores
        if _is_automatic_exclusion(score, settings)
    ]
    batch_size = max(1, int(settings.llm_prompt_batch_size or 1))
    batch_sizes = [
        min(batch_size, len(candidate_scores) - offset)
        for offset in range(0, len(candidate_scores), batch_size)
    ]
    classifier_error_count = sum(
        bool(str(score.llm_error or "")) for score in candidate_scores
    )
    qwen_scores = [score for score in pair_scores if score.similarity_source != TEXT_DUPLICATE_SOURCE]
    return {
        "raw_count": len(raw_records),
        "retained_count": len(retained_records),
        "removed_count": len(removed_records),
        "pair_score_count": len(pair_scores),
        "eligible_pair_count": len(pair_scores),
        "evaluated_pair_count": len(pair_scores),
        "inferred_pair_count": 0,
        "pruned_after_removal_count": 0,
        "qwen_threshold_candidate_count": len(candidate_scores),
        "classifier_candidate_count": len(candidate_scores),
        "automatic_exclusion_pair_count": len(automatic_scores),
        "below_threshold_count": sum(
            _similarity_decision_band(score, settings) == "below_lower"
            for score in pair_scores
        ),
        "classifier_adjudicated_count": sum(
            bool(score.llm_adjudicated) for score in candidate_scores
        ),
        "classifier_include_count": sum(
            str(score.llm_decision or "") == "include"
            for score in candidate_scores
        ),
        "classifier_exclude_count": sum(
            str(score.llm_decision or "") == "exclude"
            for score in candidate_scores
        ),
        "classifier_error_count": classifier_error_count,
        "classifier_fail_safe_count": classifier_error_count,
        "classifier_request_count": len(batch_sizes),
        "classifier_batch_sizes": batch_sizes,
        "same_group_pair_count": sum(
            score.structural_relation == "same_group" for score in pair_scores
        ),
        "cross_depth_pair_count": sum(
            score.structural_relation == "cross_depth" for score in pair_scores
        ),
        "same_depth_pair_count": sum(
            score.structural_relation == "same_depth_overlap"
            for score in pair_scores
        ),
        "same_group_removed": sum(
            record.removal_stage == "same_group" for record in removed_records
        ),
        "cross_depth_removed": sum(
            record.removal_stage == "cross_depth" for record in removed_records
        ),
        "same_depth_removed": sum(
            record.removal_stage == "same_depth" for record in removed_records
        ),
        "qwen_pair_count": len(qwen_scores),
        "text_duplicate_pair_count": len(pair_scores) - len(qwen_scores),
        "mean_qwen_similarity": (
            sum(float(score.similarity_score or 0.0) for score in qwen_scores)
            / len(qwen_scores)
            if qwen_scores
            else 0.0
        ),
        "max_qwen_similarity": max(
            (float(score.similarity_score or 0.0) for score in qwen_scores),
            default=0.0,
        ),
    }


def evaluate_flat_full_audit(
    *,
    agent_id,
    raw_items: list[dict],
    settings: RedundancySettings,
    scorer: SemanticScorer,
    pair_adjudicator: PairAdjudicator,
    progress_callback=None,
) -> FlatRedundancyResult:
    """Exhaustively score, batch-adjudicate, then eliminate one flat pathspace."""
    if isinstance(scorer, LexicalFallbackScorer):
        raise RuntimeError(
            "Flat full audit requires the configured semantic scorer; "
            "lexical fallback is not permitted."
        )
    if pair_adjudicator is None and not settings.population_qwen_only:
        raise RuntimeError(
            "Flat full audit requires a Redundancy Adjudicator classifier."
        )

    effective_settings = _flat_full_audit_effective_settings(settings)
    raw_records = flatten_pathway_items(
        raw_items,
        agent_id=agent_id,
        depth=None,
        max_reasonings_per_group=effective_settings.max_reasonings_per_group,
    )
    pairs = _candidate_flat_full_audit_pairs(
        raw_records,
        analyze_within_group=effective_settings.analyze_within_group,
    )
    _notify_progress(
        progress_callback,
        "Embedding full-audit scoring",
        processed=0,
        total=len(pairs),
        eligible_pair_count=len(pairs),
    )

    scored = list(
        _score_prefiltered_pairs(
            scorer, pairs,
            stage="flat_full_audit",
            settings=effective_settings,
        )
        or []
    )
    if len(scored) != len(pairs):
        raise RuntimeError(
            "Flat full-audit scorer returned a different number of scores "
            "than eligible pairs."
        )
    if any(
        str(score.similarity_source or "") == "lexical_fallback"
        for score in scored
    ):
        raise RuntimeError(
            "Embedding scoring failed during the flat full audit; lexical fallback "
            "is not permitted."
        )

    qwen_scores: list[SemanticPairScore] = []
    for (left, right), score in zip(pairs, scored):
        relation, shared_variables = _flat_pair_metadata(left, right)
        qwen_scores.append(
            replace(
                score,
                stage="flat_full_audit",
                left_id=left.record_id,
                right_id=right.record_id,
                left_depth=left.depth,
                right_depth=right.depth,
                left_group=left.group,
                right_group=right.group,
                left_mechanism=score.left_mechanism or left.reasoning,
                right_mechanism=score.right_mechanism or right.reasoning,
                left_explanation=score.left_explanation or left.explanation,
                right_explanation=score.right_explanation or right.explanation,
                is_redundant=_semantic_score_is_redundant(
                    score, effective_settings
                ),
                llm_decision="",
                llm_adjudicated=False,
                llm_error="",
                comparison_status="evaluated",
                skip_reason="",
                structural_relation=relation,
                shared_variables=shared_variables,
            )
        )
    _notify_progress(
        progress_callback,
        "Embedding full-audit scoring",
        processed=len(qwen_scores),
        total=len(qwen_scores),
        threshold_candidate_count=sum(
            _is_classifier_candidate(score, effective_settings)
            for score in qwen_scores
        ),
    )

    pair_scores = _apply_pair_adjudicator(
        qwen_scores,
        settings=effective_settings,
        pair_adjudicator=pair_adjudicator,
        progress_callback=progress_callback,
    )

    retained_by_id = {record.record_id: record for record in raw_records}
    removed_by_id: dict[str, PathwayRecord] = {}
    same_group_scores = [
        score
        for score in pair_scores
        if score.structural_relation == "same_group" and score.is_redundant
    ]
    _remove_redundant_components(
        retained_by_id=retained_by_id,
        removed_by_id=removed_by_id,
        scores=same_group_scores,
        removal_stage="same_group",
        settings=effective_settings,
    )

    record_by_id = {record.record_id: record for record in raw_records}
    cross_scores_by_higher: dict[str, list[SemanticPairScore]] = defaultdict(list)
    for score in pair_scores:
        if score.structural_relation != "cross_depth":
            continue
        left = record_by_id.get(score.left_id)
        right = record_by_id.get(score.right_id)
        if left is None or right is None or left.depth == right.depth:
            continue
        higher = left if left.depth > right.depth else right
        cross_scores_by_higher[higher.record_id].append(score)

    for higher in sorted(
        raw_records,
        key=lambda record: (record.depth, record.generation_order, record.record_id),
    ):
        if higher.record_id not in retained_by_id:
            continue
        live_scores = []
        for score in cross_scores_by_higher.get(higher.record_id, []):
            other_id = score.right_id if score.left_id == higher.record_id else score.left_id
            other = record_by_id.get(other_id)
            if other is not None and other_id in retained_by_id and other.depth < higher.depth:
                live_scores.append(score)
        if not live_scores:
            continue
        best_score = max(live_scores, key=_score_sort_key)
        retained_by_id[higher.record_id] = higher.with_decision(
            removal_stage="kept",
            matched_record_id=(
                best_score.right_id
                if best_score.left_id == higher.record_id
                else best_score.left_id
            ),
            best_cross_depth_score=best_score.similarity_score,
            similarity_score=best_score.similarity_score,
            similarity_source=best_score.similarity_source,
            sts_similarity=best_score.sts_similarity,
        )
        redundant_scores = [score for score in live_scores if score.is_redundant]
        if not redundant_scores:
            continue
        removal_score = max(redundant_scores, key=_score_sort_key)
        removed_by_id[higher.record_id] = _pair_score_to_record_decision(
            higher,
            removal_score,
            removal_stage="cross_depth",
        )
        retained_by_id.pop(higher.record_id, None)

    live_ids = set(retained_by_id)
    same_depth_scores = [
        score
        for score in pair_scores
        if score.structural_relation == "same_depth_overlap"
        and score.is_redundant
        and score.left_id in live_ids
        and score.right_id in live_ids
    ]
    _remove_redundant_components(
        retained_by_id=retained_by_id,
        removed_by_id=removed_by_id,
        scores=same_depth_scores,
        removal_stage="same_depth",
        settings=effective_settings,
    )

    retained_records = sorted(
        retained_by_id.values(),
        key=lambda record: record.generation_order,
    )
    removed_records = sorted(
        removed_by_id.values(),
        key=lambda record: record.generation_order,
    )
    retained_items = rebuild_items_from_records(raw_items, retained_records)
    metrics = _flat_full_audit_metrics(
        raw_records=raw_records,
        retained_records=retained_records,
        removed_records=removed_records,
        pair_scores=pair_scores,
        settings=effective_settings,
    )
    return FlatRedundancyResult(
        agent_id=str(agent_id),
        raw_records=raw_records,
        retained_records=retained_records,
        removed_records=removed_records,
        pair_scores=pair_scores,
        retained_items=retained_items,
        metrics=metrics,
    )


def _prepare_flat_full_audit_state(job, settings, scorer):
    profile_index = int(job.get("profile_index", 0) or 0)
    agent_id = str(job.get("agent_id", profile_index))
    raw_items = list(job.get("raw_items", []) or [])
    progress_callback = job.get("progress_callback")
    raw_records = flatten_pathway_items(
        raw_items,
        agent_id=agent_id,
        depth=None,
        max_reasonings_per_group=settings.max_reasonings_per_group,
    )
    pairs = _candidate_flat_full_audit_pairs(
        raw_records,
        analyze_within_group=settings.analyze_within_group,
    )
    _notify_progress(
        progress_callback,
        "Embedding full-audit scoring",
        processed=0,
        total=len(pairs),
        eligible_pair_count=len(pairs),
    )
    scored = list(
        _score_prefiltered_pairs(
            scorer, pairs,
            stage="flat_full_audit",
            settings=settings,
        )
        or []
    )
    if len(scored) != len(pairs):
        raise RuntimeError(
            "Flat full-audit scorer returned a different number of scores "
            "than eligible pairs."
        )
    if any(
        str(score.similarity_source or "") == "lexical_fallback"
        for score in scored
    ):
        raise RuntimeError(
            "Embedding scoring failed during the flat full audit; lexical fallback "
            "is not permitted."
        )
    qwen_scores = []
    for (left, right), score in zip(pairs, scored):
        relation, shared_variables = _flat_pair_metadata(left, right)
        qwen_scores.append(
            replace(
                score,
                stage="flat_full_audit",
                left_id=left.record_id,
                right_id=right.record_id,
                left_depth=left.depth,
                right_depth=right.depth,
                left_group=left.group,
                right_group=right.group,
                left_mechanism=score.left_mechanism or left.reasoning,
                right_mechanism=score.right_mechanism or right.reasoning,
                left_explanation=score.left_explanation or left.explanation,
                right_explanation=score.right_explanation or right.explanation,
                is_redundant=_semantic_score_is_redundant(score, settings),
                llm_decision="",
                llm_adjudicated=False,
                llm_error="",
                comparison_status="evaluated",
                skip_reason="",
                structural_relation=relation,
                shared_variables=shared_variables,
            )
        )
    _notify_progress(
        progress_callback,
        "Embedding full-audit scoring",
        processed=len(qwen_scores),
        total=len(qwen_scores),
        threshold_candidate_count=sum(
            _is_classifier_candidate(score, settings)
            for score in qwen_scores
        ),
    )
    return _FlatFullAuditState(
        profile_index=profile_index,
        agent_id=agent_id,
        raw_items=raw_items,
        raw_records=raw_records,
        qwen_scores=qwen_scores,
        progress_callback=progress_callback,
    )


def _finalize_flat_full_audit_state(state, pair_scores, settings):
    retained_by_id = {record.record_id: record for record in state.raw_records}
    removed_by_id: dict[str, PathwayRecord] = {}
    same_group_scores = [
        score
        for score in pair_scores
        if score.structural_relation == "same_group" and score.is_redundant
    ]
    _remove_redundant_components(
        retained_by_id=retained_by_id,
        removed_by_id=removed_by_id,
        scores=same_group_scores,
        removal_stage="same_group",
        settings=settings,
    )

    record_by_id = {record.record_id: record for record in state.raw_records}
    cross_scores_by_higher: dict[str, list[SemanticPairScore]] = defaultdict(list)
    for score in pair_scores:
        if score.structural_relation != "cross_depth":
            continue
        left = record_by_id.get(score.left_id)
        right = record_by_id.get(score.right_id)
        if left is None or right is None or left.depth == right.depth:
            continue
        higher = left if left.depth > right.depth else right
        cross_scores_by_higher[higher.record_id].append(score)

    for higher in sorted(
        state.raw_records,
        key=lambda record: (record.depth, record.generation_order, record.record_id),
    ):
        if higher.record_id not in retained_by_id:
            continue
        live_scores = []
        for score in cross_scores_by_higher.get(higher.record_id, []):
            other_id = score.right_id if score.left_id == higher.record_id else score.left_id
            other = record_by_id.get(other_id)
            if other is not None and other_id in retained_by_id and other.depth < higher.depth:
                live_scores.append(score)
        if not live_scores:
            continue
        best_score = max(live_scores, key=_score_sort_key)
        retained_by_id[higher.record_id] = higher.with_decision(
            removal_stage="kept",
            matched_record_id=(
                best_score.right_id
                if best_score.left_id == higher.record_id
                else best_score.left_id
            ),
            best_cross_depth_score=best_score.similarity_score,
            similarity_score=best_score.similarity_score,
            similarity_source=best_score.similarity_source,
            sts_similarity=best_score.sts_similarity,
        )
        redundant_scores = [score for score in live_scores if score.is_redundant]
        if not redundant_scores:
            continue
        removal_score = max(redundant_scores, key=_score_sort_key)
        removed_by_id[higher.record_id] = _pair_score_to_record_decision(
            higher,
            removal_score,
            removal_stage="cross_depth",
        )
        retained_by_id.pop(higher.record_id, None)

    live_ids = set(retained_by_id)
    same_depth_scores = [
        score
        for score in pair_scores
        if score.structural_relation == "same_depth_overlap"
        and score.is_redundant
        and score.left_id in live_ids
        and score.right_id in live_ids
    ]
    _remove_redundant_components(
        retained_by_id=retained_by_id,
        removed_by_id=removed_by_id,
        scores=same_depth_scores,
        removal_stage="same_depth",
        settings=settings,
    )
    retained_records = sorted(
        retained_by_id.values(),
        key=lambda record: record.generation_order,
    )
    removed_records = sorted(
        removed_by_id.values(),
        key=lambda record: record.generation_order,
    )
    retained_items = rebuild_items_from_records(state.raw_items, retained_records)
    metrics = _flat_full_audit_metrics(
        raw_records=state.raw_records,
        retained_records=retained_records,
        removed_records=removed_records,
        pair_scores=pair_scores,
        settings=settings,
    )
    _add_classifier_participation_metrics(metrics, pair_scores)
    return FlatRedundancyResult(
        agent_id=state.agent_id,
        raw_records=state.raw_records,
        retained_records=retained_records,
        removed_records=removed_records,
        pair_scores=pair_scores,
        retained_items=retained_items,
        metrics=metrics,
    )


def evaluate_flat_full_audit_cohort(
    *,
    jobs: list[dict],
    settings: RedundancySettings,
    scorer: SemanticScorer,
    pair_adjudicator: PairAdjudicator,
) -> list[FlatRedundancyResult]:
    """Score all agents, pool classifier candidates, then eliminate per agent."""
    if isinstance(scorer, LexicalFallbackScorer):
        raise RuntimeError(
            "Flat full audit requires the configured semantic scorer; "
            "lexical fallback is not permitted."
        )
    if pair_adjudicator is None and not settings.population_qwen_only:
        raise RuntimeError(
            "Flat full audit requires a Redundancy Adjudicator classifier."
        )
    effective_settings = _flat_full_audit_effective_settings(settings)
    ordered_jobs = sorted(
        list(jobs or []),
        key=lambda item: int(item.get("profile_index", 0) or 0),
    )
    states = [
        _prepare_flat_full_audit_state(job, effective_settings, scorer)
        for job in ordered_jobs
    ]
    score_groups = [
        {
            "profile_index": state.profile_index,
            "agent_id": state.agent_id,
            "audit_scope": "final_flat_full_audit",
            "depth": None,
            "stage": "flat_full_audit",
            "scores": state.qwen_scores,
            "progress_callback": state.progress_callback,
        }
        for state in states
    ]
    restored_groups = _apply_pooled_pair_adjudicator(
        score_groups,
        settings=effective_settings,
        pair_adjudicator=pair_adjudicator,
    )
    return [
        _finalize_flat_full_audit_state(state, scores, effective_settings)
        for state, scores in zip(states, restored_groups)
    ]


def aggregate_flat_metrics(
    results: list[FlatRedundancyResult],
    *,
    classifier_telemetry: dict | None = None,
) -> dict:
    """Aggregate final flat-audit metrics without depth-gating semantics."""
    results = list(results or [])
    pair_count = sum(
        int(result.metrics.get("qwen_pair_count", result.metrics.get("eligible_pair_count", 0)) or 0)
        for result in results
    )
    weighted_similarity = sum(
        float(result.metrics.get("mean_qwen_similarity", 0.0) or 0.0)
        * int(result.metrics.get("qwen_pair_count", result.metrics.get("eligible_pair_count", 0)) or 0)
        for result in results
    )
    sum_fields = [
        "raw_count",
        "retained_count",
        "removed_count",
        "pair_score_count",
        "eligible_pair_count",
        "evaluated_pair_count",
        "inferred_pair_count",
        "pruned_after_removal_count",
        "qwen_threshold_candidate_count",
        "classifier_candidate_count",
        "automatic_exclusion_pair_count",
        "below_threshold_count",
        "classifier_adjudicated_count",
        "classifier_include_count",
        "classifier_exclude_count",
        "classifier_error_count",
        "classifier_fail_safe_count",
        "same_group_pair_count",
        "cross_depth_pair_count",
        "same_depth_pair_count",
        "same_group_removed",
        "cross_depth_removed",
        "same_depth_removed",
    ]
    aggregate = {
        field: sum(int(result.metrics.get(field, 0) or 0) for result in results)
        for field in sum_fields
    }
    aggregate.update({
        "agent_count": len(results),
        "qwen_pair_count": pair_count,
        "text_duplicate_pair_count": sum(int(result.metrics.get("text_duplicate_pair_count", 0) or 0) for result in results),
        "mean_qwen_similarity": (
            weighted_similarity / pair_count if pair_count else 0.0
        ),
        "max_qwen_similarity": max(
            (
                float(result.metrics.get("max_qwen_similarity", 0.0) or 0.0)
                for result in results
            ),
            default=0.0,
        ),
    })
    telemetry = dict(classifier_telemetry or {})
    if telemetry:
        aggregate.update({
            "classifier_request_count": int(
                telemetry.get("classifier_request_count", 0) or 0
            ),
            "classifier_batch_sizes": list(
                telemetry.get("classifier_batch_sizes", []) or []
            ),
            "classifier_http_attempt_count": int(
                telemetry.get("classifier_http_attempt_count", 0) or 0
            ),
            "classifier_attempt_sizes": list(
                telemetry.get("classifier_attempt_sizes", []) or []
            ),
            "classifier_batch_fill_rate": float(
                telemetry.get("classifier_batch_fill_rate", 0.0) or 0.0
            ),
            "classifier_batches": list(
                telemetry.get("classifier_batches", []) or []
            ),
            "classifier_request_count_scope": "global_logical_batches",
        })
    else:
        aggregate["classifier_request_count"] = sum(
            int(result.metrics.get("classifier_request_count", 0) or 0)
            for result in results
        )
        aggregate["classifier_batch_sizes"] = [
            size
            for result in results
            for size in (result.metrics.get("classifier_batch_sizes", []) or [])
        ]
    return aggregate


def evaluate_depth_redundancy(
    *,
    agent_id,
    current_items: list[dict],
    lower_retained_records: list[PathwayRecord],
    depth: int,
    settings: RedundancySettings,
    scorer: SemanticScorer,
    pair_adjudicator: PairAdjudicator | None = None,
    progress_callback=None,
) -> DepthRedundancyResult:
    """Run Algorithm 2 for one agent/depth using the configured comparison mode."""
    if _normalise_comparison_mode(settings) == "full_audit":
        return _evaluate_depth_redundancy_full_audit(
            agent_id=agent_id,
            current_items=current_items,
            lower_retained_records=lower_retained_records,
            depth=depth,
            settings=settings,
            scorer=scorer,
            pair_adjudicator=pair_adjudicator,
            progress_callback=progress_callback,
        )
    return _evaluate_depth_redundancy_aggressive(
        agent_id=agent_id,
        current_items=current_items,
        lower_retained_records=lower_retained_records,
        depth=depth,
        settings=settings,
        scorer=scorer,
        pair_adjudicator=pair_adjudicator,
        progress_callback=progress_callback,
    )


def validate_calibration_result(result, settings):
    """Validate all evidence before runtime publishes any profile's reduction."""
    novelty_yield(result.metrics)
    if (result.metrics["raw_count"] != len(result.raw_records)
            or result.metrics["retained_count"] != len(result.retained_records)
            or len(result.raw_records) != len(result.retained_records) + len(result.removed_records)):
        raise CalibrationReviewError("Inconsistent depth review counts. Retry the depth review.")
    incomplete_scores = []
    for score in result.pair_scores:
        if score.similarity_source == TEXT_DUPLICATE_SOURCE:
            verified = duplicate_similarity(prepare_text(score.left_mechanism), prepare_text(score.right_mechanism))
            if (verified is None or not _is_text_duplicate(score) or not score.is_redundant
                    or not math.isclose(verified, score.similarity_score, rel_tol=0, abs_tol=1e-12)
                    or score.llm_adjudicated or score.classifier_request_id):
                raise CalibrationReviewError("Invalid text duplicate evidence. Retry the depth review.")
        if (score.similarity_source == "lexical_fallback"
                or not math.isfinite(float(score.similarity_score))
                or str(score.llm_error or "").strip()
                or (_is_classifier_candidate(score, settings)
                    and (not score.llm_adjudicated or score.llm_decision not in {"include", "exclude"}))):
            incomplete_scores.append({
                "left_id": score.left_id,
                "right_id": score.right_id,
                "classifier_request_id": score.classifier_request_id,
                "classifier_batch_index": score.classifier_batch_index,
                "classifier_batch_position": score.classifier_batch_position,
                "classifier_attempt_count": score.classifier_attempt_count,
                "similarity_source": score.similarity_source,
                "llm_error": str(score.llm_error or ""),
                "llm_adjudicated": bool(score.llm_adjudicated),
                "llm_decision": str(score.llm_decision or ""),
            })
    if incomplete_scores:
        raise CalibrationReviewError(
            "Similarity review did not complete successfully. Retry the depth review.",
            diagnostics={
                "reason": "incomplete_similarity_review",
                "affected_pair_count": len(incomplete_scores),
                "affected_pairs": incomplete_scores,
            },
        )


def aggregate_depth_metrics(
    results: list[DepthRedundancyResult],
    *,
    depth: int,
    sample_budget: int,
    previous_efficiency: float | None = None,
) -> dict:
    """Aggregate per-agent redundancy results into a batch-level metrics row."""
    agent_count = len(results or [])
    raw_count = sum(int(result.metrics.get("raw_count", 0) or 0) for result in results)
    retained_count = sum(
        int(result.metrics.get("retained_count", 0) or 0) for result in results
    )
    same_group_removed = sum(
        int(result.metrics.get("same_group_removed", 0) or 0) for result in results
    )
    cross_depth_removed = sum(
        int(result.metrics.get("cross_depth_removed", 0) or 0) for result in results
    )
    same_depth_removed = sum(
        int(result.metrics.get("same_depth_removed", 0) or 0) for result in results
    )
    removed_count = same_group_removed + cross_depth_removed + same_depth_removed
    pair_score_count = sum(
        int(result.metrics.get("pair_score_count", 0) or 0) for result in results
    )
    eligible_pair_count = sum(
        int(result.metrics.get("eligible_pair_count", 0) or 0) for result in results
    )
    evaluated_pair_count = sum(
        int(result.metrics.get("evaluated_pair_count", 0) or 0) for result in results
    )
    inferred_pair_count = sum(
        int(result.metrics.get("inferred_pair_count", 0) or 0) for result in results
    )
    pruned_after_removal_count = sum(
        int(result.metrics.get("pruned_after_removal_count", 0) or 0)
        for result in results
    )
    sts_evaluated_count = sum(
        int(result.metrics.get("sts_evaluated_count", 0) or 0)
        for result in results
    )
    bi_encoder_primary_count = sum(
        int(result.metrics.get("bi_encoder_primary_count", 0) or 0)
        for result in results
    )
    bi_encoder_skipped_count = sum(
        int(result.metrics.get("bi_encoder_skipped_count", 0) or 0)
        for result in results
    )
    bi_encoder_passed_count = sum(
        int(result.metrics.get("bi_encoder_passed_count", 0) or 0)
        for result in results
    )
    bi_encoder_score_count = (
        bi_encoder_primary_count + bi_encoder_skipped_count + bi_encoder_passed_count
    )
    weighted_bi_encoder_total = sum(
        float(result.metrics.get("mean_bi_encoder_similarity", 0.0) or 0.0)
        * (
            int(result.metrics.get("bi_encoder_primary_count", 0) or 0)
            + int(result.metrics.get("bi_encoder_skipped_count", 0) or 0)
            + int(result.metrics.get("bi_encoder_passed_count", 0) or 0)
        )
        for result in results
    )
    llm_adjudicated_count = sum(
        int(result.metrics.get("llm_adjudicated_count", 0) or 0)
        for result in results
    )
    llm_exclude_count = sum(
        int(result.metrics.get("llm_exclude_count", 0) or 0) for result in results
    )
    llm_error_count = sum(
        int(result.metrics.get("llm_error_count", 0) or 0) for result in results
    )
    below_threshold_pair_count = sum(
        int(result.metrics.get("below_threshold_pair_count", 0) or 0)
        for result in results
    )
    classifier_candidate_count = sum(
        int(result.metrics.get("classifier_candidate_count", 0) or 0)
        for result in results
    )
    automatic_exclusion_pair_count = sum(
        int(result.metrics.get("automatic_exclusion_pair_count", 0) or 0)
        for result in results
    )
    denominator = max(1, int(sample_budget or 1) * max(1, agent_count))
    efficiency = retained_count / denominator
    if previous_efficiency is None:
        delta_efficiency = efficiency
    else:
        delta_efficiency = efficiency - float(previous_efficiency)
    return {
        "depth": int(depth),
        "agent_count": int(agent_count),
        "raw_count": int(raw_count),
        "retained_count": int(retained_count),
        "removed_count": int(removed_count),
        "same_group_removed": int(same_group_removed),
        "cross_depth_removed": int(cross_depth_removed),
        "same_depth_removed": int(same_depth_removed),
        "pair_score_count": int(pair_score_count),
        "eligible_pair_count": int(eligible_pair_count),
        "evaluated_pair_count": int(evaluated_pair_count),
        "inferred_pair_count": int(inferred_pair_count),
        "pruned_after_removal_count": int(pruned_after_removal_count),
        "sts_evaluated_count": int(sts_evaluated_count),
        "bi_encoder_primary_count": int(bi_encoder_primary_count),
        "bi_encoder_skipped_count": int(bi_encoder_skipped_count),
        "bi_encoder_passed_count": int(bi_encoder_passed_count),
        "mean_bi_encoder_similarity": (
            weighted_bi_encoder_total / bi_encoder_score_count
            if bi_encoder_score_count
            else 0.0
        ),
        "max_bi_encoder_similarity": max(
            (
                float(result.metrics.get("max_bi_encoder_similarity", 0.0) or 0.0)
                for result in results
            ),
            default=0.0,
        ),
        "llm_adjudicated_count": int(llm_adjudicated_count),
        "llm_exclude_count": int(llm_exclude_count),
        "llm_error_count": int(llm_error_count),
        "below_threshold_pair_count": int(below_threshold_pair_count),
        "classifier_candidate_count": int(classifier_candidate_count),
        "automatic_exclusion_pair_count": int(automatic_exclusion_pair_count),
        "red_rate": 1.0 - (retained_count / raw_count) if raw_count else 0.0,
        "red_rate_same_group": same_group_removed / raw_count if raw_count else 0.0,
        "red_rate_cross_depth": cross_depth_removed / raw_count if raw_count else 0.0,
        "red_rate_same_depth": same_depth_removed / raw_count if raw_count else 0.0,
        "xred": cross_depth_removed / raw_count if raw_count else 0.0,
        "k_rate": retained_count / raw_count if raw_count else 0.0,
        "efficiency": efficiency,
        "delta_efficiency": delta_efficiency,
        "max_similarity_score": max(
            (
                float(result.metrics.get("max_similarity_score", 0.0) or 0.0)
                for result in results
            ),
            default=0.0,
        ),
        "max_sts_similarity": max(
            (float(result.metrics.get("max_sts_similarity", 0.0) or 0.0) for result in results),
            default=0.0,
        ),
        "max_cross_depth_score": max(
            (float(result.metrics.get("max_cross_depth_score", 0.0) or 0.0) for result in results),
            default=0.0,
        ),
    }


def decide_depth_permission(
    *,
    completed_depth: int,
    max_depth: int,
    metrics: dict,
    settings: RedundancySettings,
    recent_stop_history: list[bool] | None = None,
    permission_history: dict | None = None,
) -> dict:
    """Return the batch-level permission object for the next depth."""
    completed_depth = int(completed_depth)
    max_depth = int(max_depth)
    if settings.depth_stop_rule == NOVELTY_DEPTH_STOP_RULE:
        return decide_novelty_permission(
            completed_depth=completed_depth, max_depth=max_depth, metrics=metrics,
            threshold=settings.novelty_yield_threshold, patience=settings.depth_patience,
            permission_history=permission_history, recent_stop_history=recent_stop_history,
        )
    history = [bool(value) for value in (recent_stop_history or [])]
    patience = max(1, int(settings.depth_patience or 1))
    prior_low_gain_count = sum(history)
    current_stop_indicator = bool(
        completed_depth >= 3
        and float(metrics.get("delta_efficiency", 0.0) or 0.0)
        <= settings.theta_delta
    )
    if completed_depth >= max_depth:
        low_gain_count = prior_low_gain_count + int(current_stop_indicator)
        return {
            "completed_depth": completed_depth,
            "next_depth": completed_depth + 1,
            "can_continue": False,
            "reason": "max_depth_ceiling_reached",
            "metrics": dict(metrics or {}),
            "stop_indicator": current_stop_indicator,
            "patience_triggered": low_gain_count >= patience,
            "low_gain_count": low_gain_count,
            "low_gain_limit": patience,
            "low_gain_remaining": max(0, patience - low_gain_count),
        }

    if completed_depth == 2:
        return {
            "completed_depth": completed_depth,
            "next_depth": completed_depth + 1,
            "can_continue": True,
            "reason": "depth2_bootstrap",
            "metrics": dict(metrics or {}),
            "stop_indicator": False,
            "patience_triggered": False,
            "low_gain_count": prior_low_gain_count,
            "low_gain_limit": patience,
            "low_gain_remaining": max(0, patience - prior_low_gain_count),
        }

    # DeltaEff is the adaptive depth signal. XRed and KRate remain available
    # in metrics/settings for diagnostics and bundle compatibility, but do not
    # participate in the continuation decision.
    stop_indicator = current_stop_indicator
    low_gain_count = prior_low_gain_count + int(stop_indicator)
    patience_triggered = low_gain_count >= patience
    return {
        "completed_depth": completed_depth,
        "next_depth": completed_depth + 1,
        "can_continue": not patience_triggered,
        "reason": "algorithm_2_stop" if patience_triggered else "algorithm_2_continue",
        "metrics": dict(metrics or {}),
        "stop_indicator": stop_indicator,
        "patience_triggered": patience_triggered,
        "low_gain_count": low_gain_count,
        "low_gain_limit": patience,
        "low_gain_remaining": max(0, patience - low_gain_count),
    }


def records_to_dicts(records: list[PathwayRecord]) -> list[dict]:
    """Serialize pathway records for Streamlit session state and audit views."""
    return [
        {
            "record_id": record.record_id,
            "agent_id": record.agent_id,
            "depth": record.depth,
            "group": list(record.group),
            "mechanism": record.reasoning,
            "reasoning": record.reasoning,
            "explanation": record.explanation,
            "quality_score": record.quality_score,
            "generation_order": record.generation_order,
            "source_item_index": record.source_item_index,
            "source_reasoning_index": record.source_reasoning_index,
            "source_kind": record.source_kind,
            "removal_stage": record.removal_stage,
            "matched_record_id": record.matched_record_id,
            "best_cross_depth_score": record.best_cross_depth_score,
            "similarity_score": record.similarity_score,
            "similarity_source": record.similarity_source,
            "sts_similarity": record.sts_similarity,
        }
        for record in records or []
    ]


def pair_scores_to_dicts(scores: list[SemanticPairScore]) -> list[dict]:
    """Serialize pair-score audit rows."""
    return [
        {
            "stage": score.stage,
            "left_id": score.left_id,
            "right_id": score.right_id,
            "left_depth": score.left_depth,
            "right_depth": score.right_depth,
            "left_group": list(score.left_group),
            "right_group": list(score.right_group),
            "left_mechanism": score.left_mechanism,
            "right_mechanism": score.right_mechanism,
            "left_explanation": score.left_explanation,
            "right_explanation": score.right_explanation,
            "similarity_score": score.similarity_score,
            "similarity_source": score.similarity_source,
            "sts_similarity": score.sts_similarity,
            "bi_encoder_similarity": score.bi_encoder_similarity,
            "bi_encoder_gate_decision": score.bi_encoder_gate_decision,
            "sts_evaluated": score.sts_evaluated,
            "is_redundant": score.is_redundant,
            "llm_decision": score.llm_decision,
            "llm_adjudicated": score.llm_adjudicated,
            "llm_error": score.llm_error,
            "comparison_status": score.comparison_status,
            "skip_reason": score.skip_reason,
            "structural_relation": score.structural_relation,
            "shared_variables": list(score.shared_variables),
            "classifier_request_id": score.classifier_request_id,
            "classifier_batch_index": score.classifier_batch_index,
            "classifier_batch_position": score.classifier_batch_position,
            "classifier_batch_size": score.classifier_batch_size,
            "classifier_attempt_count": score.classifier_attempt_count,
        }
        for score in scores or []
    ]


def records_from_dicts(records: list[dict]) -> list[PathwayRecord]:
    """Restore pathway records written by :func:`records_to_dicts`."""
    restored = []
    for payload in records or []:
        payload = dict(payload or {})
        restored.append(PathwayRecord(
            record_id=str(payload.get("record_id") or ""),
            agent_id=str(payload.get("agent_id") or ""),
            depth=int(payload.get("depth", 0) or 0),
            group=tuple(str(value) for value in payload.get("group", []) or []),
            reasoning=str(
                payload.get("reasoning")
                or payload.get("mechanism")
                or ""
            ),
            explanation=str(payload.get("explanation") or ""),
            quality_score=float(payload.get("quality_score", 1.0) or 0.0),
            generation_order=int(payload.get("generation_order", 0) or 0),
            source_item_index=int(payload.get("source_item_index", 0) or 0),
            source_reasoning_index=int(
                payload.get("source_reasoning_index", 0) or 0
            ),
            source_kind=str(payload.get("source_kind") or ""),
            removal_stage=str(payload.get("removal_stage") or "kept"),
            matched_record_id=str(payload.get("matched_record_id") or ""),
            best_cross_depth_score=float(
                payload.get("best_cross_depth_score", 0.0) or 0.0
            ),
            similarity_score=float(payload.get("similarity_score", 0.0) or 0.0),
            similarity_source=str(payload.get("similarity_source") or ""),
            sts_similarity=float(payload.get("sts_similarity", 0.0) or 0.0),
        ))
    return restored


def pair_scores_from_dicts(scores: list[dict]) -> list[SemanticPairScore]:
    """Restore semantic pair scores written by :func:`pair_scores_to_dicts`."""
    restored = []
    for payload in scores or []:
        payload = dict(payload or {})
        restored.append(SemanticPairScore(
            stage=str(payload.get("stage") or ""),
            left_id=str(payload.get("left_id") or ""),
            right_id=str(payload.get("right_id") or ""),
            left_depth=int(payload.get("left_depth", 0) or 0),
            right_depth=int(payload.get("right_depth", 0) or 0),
            left_group=tuple(
                str(value) for value in payload.get("left_group", []) or []
            ),
            right_group=tuple(
                str(value) for value in payload.get("right_group", []) or []
            ),
            similarity_score=float(payload.get("similarity_score", 0.0) or 0.0),
            similarity_source=str(payload.get("similarity_source") or ""),
            sts_similarity=float(payload.get("sts_similarity", 0.0) or 0.0),
            bi_encoder_similarity=float(
                payload.get("bi_encoder_similarity", 0.0) or 0.0
            ),
            bi_encoder_gate_decision=str(
                payload.get("bi_encoder_gate_decision") or "not_run"
            ),
            sts_evaluated=bool(payload.get("sts_evaluated", False)),
            left_mechanism=str(payload.get("left_mechanism") or ""),
            right_mechanism=str(payload.get("right_mechanism") or ""),
            left_explanation=str(payload.get("left_explanation") or ""),
            right_explanation=str(payload.get("right_explanation") or ""),
            is_redundant=bool(payload.get("is_redundant", False)),
            llm_decision=str(payload.get("llm_decision") or ""),
            llm_adjudicated=bool(payload.get("llm_adjudicated", False)),
            llm_error=str(payload.get("llm_error") or ""),
            comparison_status=str(payload.get("comparison_status") or "evaluated"),
            skip_reason=str(payload.get("skip_reason") or ""),
            structural_relation=str(payload.get("structural_relation") or ""),
            shared_variables=tuple(
                str(value) for value in payload.get("shared_variables", []) or []
            ),
            classifier_request_id=str(payload.get("classifier_request_id") or ""),
            classifier_batch_index=int(
                payload.get("classifier_batch_index", 0) or 0
            ),
            classifier_batch_position=int(
                payload.get("classifier_batch_position", 0) or 0
            ),
            classifier_batch_size=int(payload.get("classifier_batch_size", 0) or 0),
            classifier_attempt_count=int(
                payload.get("classifier_attempt_count", 0) or 0
            ),
        ))
    return restored


def _bounded_pair_batch_end(pairs, start, maximum_unique_texts, pair_limit=PAIR_BATCH_LIMIT, text_key=_normalise_text):
    start = max(0, int(start or 0))
    maximum_unique_texts = max(2, int(maximum_unique_texts or 2))
    seen = set()
    end = start
    for left, right in islice(pairs, start, start + pair_limit):
        additions = {text_key(left.reasoning), text_key(right.reasoning)} - seen
        if end > start and len(seen) + len(additions) > maximum_unique_texts:
            break
        seen.update(additions)
        end += 1
        if len(seen) >= maximum_unique_texts:
            break
    return end


def _flat_full_audit_effective_settings(settings: RedundancySettings):
    return replace(
        settings,
        comparison_mode="full_audit",
        use_sts=False,
        use_llm_adjudicator=not settings.population_qwen_only,
        llm_adjudicator_fail_policy="include",
    )


def _flat_full_audit_digest_settings(settings: RedundancySettings) -> dict:
    """Return settings that can change audit identities or model decisions."""
    return {
        **({"population_qwen_only": True} if settings.population_qwen_only else {}),
        "max_reasonings_per_group": int(settings.max_reasonings_per_group),
        "analyze_within_group": bool(settings.analyze_within_group),
        "theta_mu": float(settings.theta_mu),
        "theta_mu_upper": float(settings.theta_mu_upper),
        "comparison_mode": str(settings.comparison_mode or "full_audit"),
        "bi_encoder_provider": str(settings.bi_encoder_provider or ""),
        "bi_encoder_model_name": str(settings.bi_encoder_model_name or ""),
        "bi_encoder_normalize_embeddings": bool(
            settings.bi_encoder_normalize_embeddings
        ),
        "bi_encoder_truncate_dim": int(settings.bi_encoder_truncate_dim or 0),
        "bi_encoder_prompt_name": str(settings.bi_encoder_prompt_name or ""),
        "bi_encoder_prompt": str(settings.bi_encoder_prompt or ""),
        "bi_encoder_attention": str(settings.bi_encoder_attention or "default"),
    }


def _flat_audit_record_identity(record: PathwayRecord) -> dict:
    return {
        "record_id": str(record.record_id),
        "depth": int(record.depth),
        "group": [str(value) for value in record.group],
        "mechanism": str(record.reasoning or ""),
        "explanation": str(record.explanation or ""),
        "source_item_index": int(record.source_item_index),
        "source_reasoning_index": int(record.source_reasoning_index),
        "source_kind": str(record.source_kind or ""),
    }


def _flat_full_audit_input_context(
    *,
    agent_id,
    raw_items: list[dict],
    settings: RedundancySettings,
):
    effective_settings = _flat_full_audit_effective_settings(settings)
    raw_records = flatten_pathway_items(
        raw_items,
        agent_id=agent_id,
        depth=None,
        max_reasonings_per_group=effective_settings.max_reasonings_per_group,
    )
    pairs = _candidate_flat_full_audit_pairs(
        raw_records,
        analyze_within_group=effective_settings.analyze_within_group,
    )
    digest_payload = {
        "audit_input_contract_version": AUDIT_INPUT_CONTRACT_VERSION,
        "agent_id": str(agent_id),
        "settings": _flat_full_audit_digest_settings(effective_settings),
        "records": [_flat_audit_record_identity(record) for record in raw_records],
    }
    digest = hashlib.sha256(
        json.dumps(
            digest_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    manifest = {
        "audit_input_contract_version": AUDIT_INPUT_CONTRACT_VERSION,
        "audit_input_digest": digest,
        "agent_id": str(agent_id),
        "raw_record_count": len(raw_records),
        "eligible_pair_count": len(pairs),
    }
    return effective_settings, raw_records, pairs, manifest


def _score_payload_identity(payload: dict, side: str) -> tuple:
    return (
        int(payload.get(f"{side}_depth", 0) or 0),
        tuple(str(value) for value in payload.get(f"{side}_group", []) or []),
        str(payload.get(f"{side}_mechanism") or ""),
        str(payload.get(f"{side}_explanation") or ""),
    )


def flat_full_audit_score_compatibility(
    *,
    agent_id,
    raw_items: list[dict],
    pair_score_payloads: list[dict],
    settings: RedundancySettings,
    allow_partial: bool = False,
) -> dict:
    """Compare committed score identities with the current durable input."""
    _effective, raw_records, pairs, manifest = _flat_full_audit_input_context(
        agent_id=agent_id,
        raw_items=list(raw_items or []),
        settings=settings,
    )
    expected_by_id = {
        record.record_id: (
            int(record.depth),
            tuple(str(value) for value in record.group),
            str(record.reasoning or ""),
            str(record.explanation or ""),
        )
        for record in raw_records
    }
    expected_pairs = PairStream(lambda: ((str(left.record_id), str(right.record_id))
                                        for left, right in pairs))
    scores = [dict(payload or {}) for payload in pair_score_payloads or []]
    actual_pairs = [
        (str(payload.get("left_id") or ""), str(payload.get("right_id") or ""))
        for payload in scores
    ]
    compared_expected_pairs = islice(expected_pairs, len(actual_pairs))
    pair_position_mismatch_count = sum(
        actual != expected
        for actual, expected in zip(actual_pairs, compared_expected_pairs)
    )
    if len(actual_pairs) > len(expected_pairs):
        pair_position_mismatch_count += len(actual_pairs) - len(expected_pairs)
    elif not allow_partial and len(actual_pairs) < len(expected_pairs):
        pair_position_mismatch_count += len(expected_pairs) - len(actual_pairs)

    scored_record_ids = set()
    missing_ids = set()
    changed_ids = set()
    for payload in scores:
        for side in ("left", "right"):
            record_id = str(payload.get(f"{side}_id") or "")
            scored_record_ids.add(record_id)
            expected_identity = expected_by_id.get(record_id)
            if expected_identity is None:
                missing_ids.add(record_id)
                continue
            if _score_payload_identity(payload, side) != expected_identity:
                changed_ids.add(record_id)

    expected_scored_ids = {
        record_id
        for pair in expected_pairs
        for record_id in pair
    }
    unscored_ids = (
        set()
        if allow_partial
        else expected_scored_ids.difference(scored_record_ids)
    )
    compatible = not (
        missing_ids
        or changed_ids
        or unscored_ids
        or pair_position_mismatch_count
    )
    return {
        **manifest,
        "compatible": bool(compatible),
        "actual_pair_count": len(actual_pairs),
        "expected_pair_count": len(expected_pairs),
        "missing_scored_record_count": len(missing_ids),
        "missing_scored_record_ids": sorted(missing_ids)[:10],
        "changed_record_count": len(changed_ids),
        "changed_record_ids": sorted(changed_ids)[:10],
        "unscored_durable_record_count": len(unscored_ids),
        "unscored_durable_record_ids": sorted(unscored_ids)[:10],
        "pair_position_mismatch_count": int(pair_position_mismatch_count),
    }


def flat_full_audit_manifest(
    *,
    agent_id,
    raw_items: list[dict],
    settings: RedundancySettings,
) -> dict:
    """Return deterministic identity and counts for the resumable audit."""
    _effective, _records, _pairs, manifest = _flat_full_audit_input_context(
        agent_id=agent_id,
        raw_items=list(raw_items or []),
        settings=settings,
    )
    return manifest


def score_flat_full_audit_batch(
    *,
    agent_id,
    raw_items: list[dict],
    settings: RedundancySettings,
    scorer: SemanticScorer,
    pair_start: int,
    maximum_unique_texts: int,
) -> dict:
    """Score one bounded Qwen provider batch for a resumable flat audit."""
    if isinstance(scorer, LexicalFallbackScorer):
        raise RuntimeError("Flat full audit requires a semantic encoder; lexical fallback is disabled.")
    effective_settings, raw_records, pairs, manifest = (
        _flat_full_audit_input_context(
            agent_id=agent_id,
            raw_items=list(raw_items or []),
            settings=settings,
        )
    )
    start = max(0, int(pair_start or 0))
    if start >= len(pairs):
        return {
            "audit_input_contract_version": AUDIT_INPUT_CONTRACT_VERSION,
            "audit_input_digest": manifest["audit_input_digest"],
            "pair_start": start,
            "pair_end": start,
            "pair_total": len(pairs),
            "scores": [],
            "threshold_candidate_count": 0,
        }
    _, pair_limit = embedding_window_limits(effective_settings)
    text_key = str if settings.bi_encoder_model_name == OPENROUTER_OPENAI_EMBEDDING_MODEL else _normalise_text
    end = _bounded_pair_batch_end(pairs, start, maximum_unique_texts, pair_limit, text_key)
    batch_pairs = pairs[start:end]
    scored = list(
        _score_prefiltered_pairs(
            scorer, batch_pairs,
            stage="flat_full_audit",
            settings=effective_settings,
        )
        or []
    )
    if len(scored) != len(batch_pairs):
        raise RuntimeError(
            "Flat full-audit scorer returned a different number of scores "
            "than its provider batch."
        )
    if any(
        str(score.similarity_source or "") == "lexical_fallback"
        for score in scored
    ):
        raise RuntimeError(
            "Embedding scoring failed during the flat full audit; lexical fallback "
            "is not permitted."
        )
    qwen_scores = []
    for (left, right), score in zip(batch_pairs, scored):
        relation, shared_variables = _flat_pair_metadata(left, right)
        qwen_scores.append(replace(
            score,
            stage="flat_full_audit",
            left_id=left.record_id,
            right_id=right.record_id,
            left_depth=left.depth,
            right_depth=right.depth,
            left_group=left.group,
            right_group=right.group,
            left_mechanism=score.left_mechanism or left.reasoning,
            right_mechanism=score.right_mechanism or right.reasoning,
            left_explanation=score.left_explanation or left.explanation,
            right_explanation=score.right_explanation or right.explanation,
            is_redundant=_semantic_score_is_redundant(
                score, effective_settings
            ),
            llm_decision="",
            llm_adjudicated=False,
            llm_error="",
            comparison_status="evaluated",
            skip_reason="",
            structural_relation=relation,
            shared_variables=shared_variables,
        ))
    return {
        "audit_input_contract_version": AUDIT_INPUT_CONTRACT_VERSION,
        "audit_input_digest": manifest["audit_input_digest"],
        "pair_start": start,
        "pair_end": end,
        "pair_total": len(pairs),
        "scores": pair_scores_to_dicts(qwen_scores),
        "threshold_candidate_count": sum(
            _is_classifier_candidate(score, effective_settings)
            for score in qwen_scores
        ),
    }


def canonical_classifier_pair_key(left_id, right_id) -> str:
    """Return a stable unordered key for one classifier-eligible pair."""
    left_id = str(left_id or "")
    right_id = str(right_id or "")
    left_id, right_id = sorted((left_id, right_id))
    return f"{left_id}\u241f{right_id}"


def build_bounded_classifier_sets(
    qwen_score_payloads: list[dict],
    *,
    settings: RedundancySettings,
    profile_index: int,
    agent_id,
    audit_input_digest: str = "",
    max_items: int = CLASSIFIER_SET_MAX_ITEMS,
) -> list[dict]:
    """Cover every classifier candidate with one deterministic bounded set.

    Pathways may occur in multiple sets, but every threshold-eligible pair is
    owned by exactly one set.  Ownership is what later guards LLM cluster
    output from creating unsupported or duplicate pair decisions.
    """
    max_items = max(2, int(max_items or CLASSIFIER_SET_MAX_ITEMS))
    audit_input_digest = str(audit_input_digest or "").strip().lower()
    digest_tag = f"a{audit_input_digest[:16]}-" if audit_input_digest else ""
    scores = pair_scores_from_dicts(qwen_score_payloads)
    remaining: dict[str, dict] = {}
    item_payload_by_id: dict[str, dict] = {}
    item_order: dict[str, int] = {}

    def _remember_item(item_id, mechanism):
        clean_id = str(item_id or "")
        if clean_id not in item_order:
            item_order[clean_id] = len(item_order)
            item_payload_by_id[clean_id] = {
                "item_id": clean_id,
                "sentence": str(mechanism or ""),
            }

    for score_position, score in enumerate(scores):
        if not _is_classifier_candidate(score, settings):
            continue
        pair_key = canonical_classifier_pair_key(score.left_id, score.right_id)
        if pair_key in remaining:
            raise ValueError(f"Duplicate classifier candidate pair: {pair_key}")
        _remember_item(score.left_id, score.left_mechanism)
        _remember_item(score.right_id, score.right_mechanism)
        remaining[pair_key] = {
            "pair_key": pair_key,
            "left_id": str(score.left_id),
            "right_id": str(score.right_id),
            "score_position": int(score_position),
        }

    comparison_sets = []
    while remaining:
        adjacency: dict[str, set[str]] = defaultdict(set)
        for edge in remaining.values():
            left_id = edge["left_id"]
            right_id = edge["right_id"]
            adjacency[left_id].add(right_id)
            adjacency[right_id].add(left_id)

        seed = min(
            remaining.values(),
            key=lambda edge: (
                int(edge["score_position"]),
                item_order[edge["left_id"]],
                item_order[edge["right_id"]],
                edge["pair_key"],
            ),
        )
        member_ids = {seed["left_id"], seed["right_id"]}
        while len(member_ids) < max_items:
            candidates = set()
            for member_id in member_ids:
                candidates.update(adjacency.get(member_id, ()))
            candidates.difference_update(member_ids)
            if not candidates:
                break

            def _candidate_key(candidate_id):
                gain = sum(
                    neighbour_id in member_ids
                    for neighbour_id in adjacency.get(candidate_id, ())
                )
                return (
                    gain,
                    -item_order[candidate_id],
                    candidate_id,
                )

            selected_id = max(candidates, key=_candidate_key)
            if _candidate_key(selected_id)[0] <= 0:
                break
            member_ids.add(selected_id)

        owned_edges = sorted(
            (
                edge
                for edge in remaining.values()
                if edge["left_id"] in member_ids
                and edge["right_id"] in member_ids
            ),
            key=lambda edge: (
                int(edge["score_position"]),
                edge["pair_key"],
            ),
        )
        if not owned_edges:  # defensive: the seed must always be owned
            raise RuntimeError("Classifier set cover failed to own its seed pair.")

        ordered_member_ids = sorted(
            member_ids,
            key=lambda item_id: (item_order[item_id], item_id),
        )
        set_index = len(comparison_sets)
        comparison_sets.append({
            "classifier_contract_version": CLASSIFIER_CONTRACT_VERSION,
            "audit_input_contract_version": AUDIT_INPUT_CONTRACT_VERSION,
            "audit_input_digest": audit_input_digest,
            "set_id": (
                f"classifier-set-p{int(profile_index):05d}-"
                f"{digest_tag}s{set_index:08d}"
            ),
            "set_index": set_index,
            "profile_index": int(profile_index),
            "agent_id": str(agent_id),
            "audit_scope": "final_flat_full_audit",
            "stage": "flat_full_audit",
            "items": [
                dict(item_payload_by_id[item_id])
                for item_id in ordered_member_ids
            ],
            "owned_pairs": [dict(edge) for edge in owned_edges],
        })
        for edge in owned_edges:
            remaining.pop(edge["pair_key"], None)

    return comparison_sets


def classifier_set_manifest_metrics(comparison_sets: list[dict]) -> dict:
    """Return workload metrics for one or more bounded comparison sets."""
    comparison_sets = [dict(payload or {}) for payload in comparison_sets or []]
    item_counts = [len(payload.get("items", []) or []) for payload in comparison_sets]
    return {
        "classifier_contract_version": CLASSIFIER_CONTRACT_VERSION,
        "classifier_set_count": len(comparison_sets),
        "classifier_set_item_occurrences": sum(item_counts),
        "classifier_set_max_items": max(item_counts, default=0),
        "classifier_set_mean_items": (
            sum(item_counts) / len(item_counts) if item_counts else 0.0
        ),
        "classifier_owned_pair_count": sum(
            len(payload.get("owned_pairs", []) or [])
            for payload in comparison_sets
        ),
    }


def restore_flat_classifier_set_scores(
    qwen_score_payloads: list[dict],
    set_result_payloads: list[dict],
    *,
    settings: RedundancySettings,
) -> list[dict]:
    """Restore guarded compatible set decisions into original pair-score order."""
    qwen_scores = pair_scores_from_dicts(qwen_score_payloads)
    original, gated, eligible, positions = _prepare_pair_adjudication(
        qwen_scores,
        settings=settings,
    )
    eligible_by_key = {
        canonical_classifier_pair_key(score.left_id, score.right_id): score
        for score in eligible
    }
    decision_by_key = {}
    for result in set_result_payloads or []:
        result = dict(result or {})
        if (
            int(result.get("classifier_contract_version", 0) or 0)
            not in COMPATIBLE_CLASSIFIER_CONTRACT_VERSIONS
        ):
            continue
        error = str(result.get("llm_error") or "")
        for decision_payload in result.get("pair_decisions", []) or []:
            decision_payload = dict(decision_payload or {})
            pair_key = str(decision_payload.get("pair_key") or "")
            if pair_key not in eligible_by_key or pair_key in decision_by_key:
                continue
            decision = str(decision_payload.get("decision") or "").strip().lower()
            if decision not in {"include", "exclude"}:
                continue
            score = eligible_by_key[pair_key]
            decision_by_key[pair_key] = replace(
                score,
                is_redundant=(decision == "exclude"),
                llm_decision=decision,
                llm_adjudicated=not bool(error),
                llm_error=error,
                classifier_request_id=str(result.get("classifier_request_id") or ""),
                classifier_batch_index=int(
                    result.get("classifier_batch_index", 0) or 0
                ),
                classifier_batch_position=int(
                    result.get("classifier_batch_position", 0) or 0
                ),
                classifier_batch_size=int(
                    result.get("classifier_batch_size", 0) or 0
                ),
                classifier_attempt_count=int(
                    result.get("classifier_attempt_count", 0) or 0
                ),
            )

    fail_decision = _normalise_llm_fail_policy(settings)
    restored_eligible = []
    for score in eligible:
        pair_key = canonical_classifier_pair_key(score.left_id, score.right_id)
        restored_eligible.append(
            decision_by_key.get(pair_key)
            or replace(
                score,
                is_redundant=(fail_decision == "exclude"),
                llm_decision=fail_decision,
                llm_adjudicated=False,
                llm_error="classifier_set_missing_decision",
            )
        )
    return pair_scores_to_dicts(
        _restore_adjudicated_scores(
            original,
            gated,
            positions,
            restored_eligible,
        )
    )


def prepare_flat_classifier_scores(
    qwen_score_payloads: list[dict],
    *,
    settings: RedundancySettings,
) -> tuple[list[dict], list[dict]]:
    """Return gated base scores and classifier candidates in stable order."""
    qwen_scores = pair_scores_from_dicts(qwen_score_payloads)
    _original, gated, eligible, _positions = _prepare_pair_adjudication(
        qwen_scores,
        settings=settings,
    )
    return pair_scores_to_dicts(gated), pair_scores_to_dicts(eligible)


def restore_flat_classifier_scores(
    qwen_score_payloads: list[dict],
    adjudicated_payloads: list[dict],
    *,
    settings: RedundancySettings,
) -> list[dict]:
    """Merge committed classifier decisions into the full Qwen score order."""
    qwen_scores = pair_scores_from_dicts(qwen_score_payloads)
    original, gated, eligible, positions = _prepare_pair_adjudication(
        qwen_scores,
        settings=settings,
    )
    adjudicated = _complete_adjudicator_results(
        pair_scores_from_dicts(adjudicated_payloads),
        eligible,
        settings=settings,
    )
    return pair_scores_to_dicts(
        _restore_adjudicated_scores(original, gated, positions, adjudicated)
    )


def finalize_flat_full_audit_batches(
    *,
    agent_id,
    profile_index: int,
    raw_items: list[dict],
    pair_score_payloads: list[dict],
    settings: RedundancySettings,
) -> FlatRedundancyResult:
    """Run deterministic elimination from committed provider-batch scores."""
    diagnostics = flat_full_audit_score_compatibility(
        agent_id=agent_id,
        raw_items=list(raw_items or []),
        pair_score_payloads=list(pair_score_payloads or []),
        settings=settings,
        allow_partial=False,
    )
    if not diagnostics.get("compatible", False):
        raise AuditInputMismatchError(profile_index, diagnostics)
    effective_settings = _flat_full_audit_effective_settings(settings)
    raw_records = flatten_pathway_items(
        raw_items,
        agent_id=agent_id,
        depth=None,
        max_reasonings_per_group=effective_settings.max_reasonings_per_group,
    )
    pair_scores = pair_scores_from_dicts(pair_score_payloads)
    if effective_settings.population_qwen_only:
        pair_scores = [
            replace(
                score,
                is_redundant=_semantic_score_is_redundant(
                    score, effective_settings
                ),
            )
            for score in pair_scores
        ]
    state = _FlatFullAuditState(
        profile_index=int(profile_index),
        agent_id=str(agent_id),
        raw_items=list(raw_items or []),
        raw_records=raw_records,
        qwen_scores=[],
    )
    return _finalize_flat_full_audit_state(
        state,
        pair_scores,
        effective_settings,
    )
