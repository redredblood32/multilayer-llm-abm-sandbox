from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

PRESIM_ROOT = Path(__file__).resolve().parents[1]
if str(PRESIM_ROOT) not in sys.path:
    sys.path.insert(0, str(PRESIM_ROOT))

from pre_simulation.network_builder.llm import llm_router_network_engine as router
from pre_simulation.network_builder.runtime import network_sandbox_v0_0001 as runtime


class _FakeResponse:
    def __init__(self, status_code: int, text: str, parsed: object = None) -> None:
        self.status_code = status_code
        self.text = text
        self._parsed = parsed

    def json(self):
        if self._parsed is None:
            raise ValueError("invalid response JSON")
        return self._parsed


def _job(
    *,
    job_index: int = 0,
    agent_id: int = 1,
    candidate_ids: tuple[int, ...] = (2,),
    user_prompt: str = "original prompt",
) -> runtime._LLMPromptJob:
    return runtime._LLMPromptJob(
        job_index=job_index,
        batch_index=1,
        agent_id=agent_id,
        batch_ids=candidate_ids,
        system_prompt="fixed system",
        user_prompt=user_prompt,
        scope_kind="isolated_layer",
        scope_id="A",
    )


def _valid_response(candidate_ids: tuple[int, ...]) -> str:
    return json.dumps(
        [
            {
                "agent_id": candidate_id,
                "response": "yes",
                "reasoning": "valid",
            }
            for candidate_id in candidate_ids
        ]
    )


class ProviderEnvelopeRepairTests(unittest.TestCase):
    def test_repair_json_object_recovers_common_provider_envelopes(self) -> None:
        envelope = '{"choices": [{"message": {"content": "ok"}}]}'
        malformed_envelopes = (
            f"```json\n{envelope}\n```",
            f"provider preface\n{envelope}\nprovider suffix",
            '{"choices": [{"message": {"content": "ok"}},],}',
            '{"choices": [{"message": {"content": "line\nbreak"}}]}',
        )

        for raw_text in malformed_envelopes:
            with self.subTest(raw_text=raw_text):
                parsed = router._validate_response(
                    "OpenRouter",
                    _FakeResponse(200, raw_text),
                )
                self.assertIsInstance(parsed, dict)
                self.assertIn("choices", parsed)

    def test_provider_error_retryability_is_typed_by_status(self) -> None:
        for status_code, expected_retryable in (
            (400, False),
            (401, False),
            (403, False),
            (404, False),
            (429, True),
            (500, True),
        ):
            with self.subTest(status_code=status_code):
                with self.assertRaises(router.NetworkEngineProviderError) as caught:
                    router._validate_response(
                        "OpenRouter",
                        _FakeResponse(status_code, "provider failure"),
                    )
                self.assertEqual(caught.exception.status_code, status_code)
                self.assertEqual(caught.exception.retryable, expected_retryable)

    def test_unrepairable_successful_envelope_is_retryable(self) -> None:
        with self.assertRaises(router.NetworkEngineProviderError) as caught:
            router._validate_response(
                "OpenRouter",
                _FakeResponse(200, "upstream HTML response"),
            )
        self.assertTrue(caught.exception.retryable)


class ModelResponseRetryTests(unittest.TestCase):
    def test_repairable_array_succeeds_without_retry(self) -> None:
        calls: list[str] = []

        def fake_llm(_system_prompt: str, user_prompt: str) -> str:
            calls.append(user_prompt)
            return (
                "```json\n"
                '[{"agent_id": 2, "response": "yes", "reasoning": "ok"},]\n'
                "```"
            )

        outcomes, concurrency = runtime._execute_llm_prompt_jobs(
            [_job()],
            fake_llm,
        )

        self.assertEqual(concurrency, 1)
        self.assertEqual(len(calls), 1)
        self.assertFalse(outcomes[0].failed)
        self.assertTrue(outcomes[0].json_repaired)
        self.assertEqual(outcomes[0].attempt_count, 1)
        self.assertEqual(json.loads(outcomes[0].normalized_response)[0]["agent_id"], 2)

    def test_schema_invalid_output_retries_with_fixed_correction_prompt(self) -> None:
        calls: list[str] = []
        malformed_marker = "MALFORMED_OUTPUT_MUST_NOT_BE_ECHOED"

        def fake_llm(_system_prompt: str, user_prompt: str) -> str:
            calls.append(user_prompt)
            if len(calls) == 1:
                return malformed_marker
            return _valid_response((2, 3))

        with mock.patch.object(
            runtime,
            "LLM_JOB_RETRY_DELAYS_SECONDS",
            (0.0, 0.0),
        ):
            outcomes, _concurrency = runtime._execute_llm_prompt_jobs(
                [_job(candidate_ids=(2, 3))],
                fake_llm,
            )

        self.assertEqual(len(calls), 2)
        self.assertIn("syntactically valid JSON array only", calls[1])
        self.assertIn("[2, 3]", calls[1])
        self.assertNotIn(malformed_marker, calls[1])
        self.assertEqual(outcomes[0].attempt_count, 2)
        self.assertEqual(outcomes[0].retry_count, 1)
        self.assertFalse(outcomes[0].failed)

    def test_transient_synchronous_failure_retries_the_job(self) -> None:
        call_count = 0

        def transient_llm(_system_prompt: str, _user_prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise router.NetworkEngineProviderError(
                    "rate limited",
                    provider="OpenRouter",
                    retryable=True,
                    status_code=429,
                )
            return _valid_response((2,))

        with mock.patch.object(
            runtime,
            "LLM_JOB_RETRY_DELAYS_SECONDS",
            (0.0, 0.0),
        ):
            outcomes, _concurrency = runtime._execute_llm_prompt_jobs(
                [_job()], transient_llm
            )

        self.assertEqual(call_count, 2)
        self.assertEqual(outcomes[0].attempt_count, 2)
        self.assertFalse(outcomes[0].failed)

    def test_exhausted_isolated_jobs_reject_batches_and_complete(self) -> None:
        sandbox = runtime.NetworkSandbox(verbose=False)
        sandbox.load_agents_dataframe(
            pd.DataFrame(
                [
                    {"agent_id": 1, "agent_type": "A", "profile": "one"},
                    {"agent_id": 2, "agent_type": "A", "profile": "two"},
                ]
            )
        )
        sandbox.register_connection_contract(
            "A",
            runtime.ConnectionContractSpec(name="homophily"),
        )
        call_count = 0

        def invalid_llm(_system_prompt: str, _user_prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            return '[{"agent_id": 999, "response": "yes", "reasoning": "bad"}]'

        with mock.patch.object(
            runtime,
            "LLM_JOB_RETRY_DELAYS_SECONDS",
            (0.0, 0.0),
        ):
            result = sandbox.run_layer_sequence(
                ["A"],
                grid_size=2,
                max_steps=0,
                seed=1,
                llm_callable=invalid_llm,
            )

        layer = result.isolated_layer_results[0]
        logical_jobs = int(layer.metadata["llm_request_count"])
        self.assertGreater(logical_jobs, 0)
        self.assertEqual(call_count, logical_jobs * 3)
        self.assertEqual(layer.metadata["llm_attempt_count"], logical_jobs * 3)
        self.assertEqual(layer.metadata["llm_retry_count"], logical_jobs * 2)
        self.assertEqual(layer.metadata["llm_failed_request_count"], logical_jobs)
        self.assertEqual(layer.directed_graph.number_of_edges(), 0)
        self.assertTrue(
            all(not decision.accepted for batch in layer.decisions.values() for decision in batch)
        )
        self.assertTrue(all(entry.exhausted for entry in layer.interaction_logs))
        self.assertTrue(all(entry.error for entry in layer.interaction_logs))
        self.assertEqual(result.metadata["llm_failed_request_count"], logical_jobs)

    def test_exhausted_cross_job_rejects_batch_and_completes(self) -> None:
        sandbox = runtime.NetworkSandbox(verbose=False)
        sandbox.load_agents_dataframe(
            pd.DataFrame(
                [
                    {"agent_id": 1, "agent_type": "A", "profile": "source"},
                    {"agent_id": 2, "agent_type": "B", "profile": "target"},
                ]
            )
        )
        spec = runtime.InterLayerOrderSpec(
            order_id="retry_cross",
            bottom_layer_id="A",
            top_layer_id="B",
            bottom_movement=runtime.MovementAssignmentSpec("random_walk", {}),
            top_movement=runtime.MovementAssignmentSpec("random_walk", {}),
            logic_config={
                "enabled_modules": [
                    {"module_id": "density", "params": {"ideal_density": 0.3}}
                ],
                "operators": [],
            },
            connection_contract=runtime.ConnectionContractSpec(name="homophily"),
        )
        call_count = 0

        def invalid_llm(_system_prompt: str, _user_prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            return "final unrepairable response"

        with mock.patch.object(
            runtime,
            "LLM_JOB_RETRY_DELAYS_SECONDS",
            (0.0, 0.0),
        ):
            result = sandbox.run_inter_layer_order(
                spec,
                grid_size=2,
                max_steps=0,
                seed=0,
                llm_callable=invalid_llm,
                batch_size=20,
                movement_progress_callback=None,
                sequence_progress_callback=None,
            )

        self.assertEqual(call_count, 3)
        self.assertEqual(result.metadata["llm_request_count"], 1)
        self.assertEqual(result.metadata["llm_attempt_count"], 3)
        self.assertEqual(result.metadata["llm_retry_count"], 2)
        self.assertEqual(result.metadata["llm_failed_request_count"], 1)
        self.assertEqual(result.directed_graph.number_of_edges(), 0)
        self.assertEqual(result.interaction_logs[0].output_prompt, "final unrepairable response")
        self.assertTrue(result.interaction_logs[0].exhausted)

    def test_permanent_provider_error_fails_fast(self) -> None:
        call_count = 0

        def permanent_failure(_system_prompt: str, _user_prompt: str) -> str:
            nonlocal call_count
            call_count += 1
            raise router.NetworkEngineProviderError(
                "invalid model",
                provider="OpenRouter",
                retryable=False,
                status_code=404,
            )

        with self.assertRaisesRegex(RuntimeError, "Permanent LLM request failure"):
            runtime._execute_llm_prompt_jobs([_job()], permanent_failure)
        self.assertEqual(call_count, 1)

    def test_concurrent_retry_resends_only_the_failed_job(self) -> None:
        class FakeConcurrentLLM:
            provider = "openrouter"
            concurrent_requests = 2

            def __init__(self) -> None:
                self.calls = {"one": 0, "two": 0}

            def __call__(self, _system_prompt: str, _user_prompt: str) -> str:
                raise AssertionError("synchronous path must not be used")

            async def async_call(self, _system_prompt: str, user_prompt: str) -> str:
                key = "one" if "job one" in user_prompt else "two"
                self.calls[key] += 1
                if key == "one" and self.calls[key] == 1:
                    return "not json"
                return _valid_response((2,) if key == "one" else (4,))

        llm = FakeConcurrentLLM()
        jobs = [
            _job(job_index=0, candidate_ids=(2,), user_prompt="job one"),
            _job(
                job_index=1,
                agent_id=3,
                candidate_ids=(4,),
                user_prompt="job two",
            ),
        ]
        with mock.patch.object(
            runtime,
            "LLM_JOB_RETRY_DELAYS_SECONDS",
            (0.0, 0.0),
        ):
            outcomes, concurrency = runtime._execute_llm_prompt_jobs(jobs, llm)

        self.assertEqual(concurrency, 2)
        self.assertEqual(llm.calls, {"one": 2, "two": 1})
        self.assertEqual([outcome.attempt_count for outcome in outcomes], [2, 1])
        self.assertTrue(all(not outcome.failed for outcome in outcomes))

    def test_no_llm_retry_counters_remain_zero(self) -> None:
        sandbox = runtime.NetworkSandbox(verbose=False)
        sandbox.load_agents_dataframe(
            pd.DataFrame(
                [
                    {"agent_id": 1, "agent_type": "A", "profile": "one"},
                    {"agent_id": 2, "agent_type": "A", "profile": "two"},
                ]
            )
        )
        sandbox.register_connection_contract(
            "A",
            runtime.ConnectionContractSpec(name="no_llm"),
        )
        result = sandbox.run_layer_sequence(
            ["A"],
            grid_size=2,
            max_steps=0,
            seed=1,
        )

        for key in (
            "llm_request_count",
            "llm_attempt_count",
            "llm_retry_count",
            "llm_repaired_response_count",
            "llm_failed_request_count",
        ):
            self.assertEqual(result.metadata[key], 0)


if __name__ == "__main__":
    unittest.main()
