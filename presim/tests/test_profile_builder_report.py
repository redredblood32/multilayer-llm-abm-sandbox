from __future__ import annotations

import csv
import hashlib
import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from docx import Document
from docx.enum.section import WD_ORIENT
from shared_json_io import load_json as load_stored_json

from pre_simulation.profile_builder.domain.state import PruningRule
from pre_simulation.profile_builder.orchestration.order_scheduler import (
    OrderRuntime,
    ProfileOrderBatchController,
    advance_profile_order_batch,
)
from pre_simulation.profile_builder.storage.profile_builder_report import (
    REPORT_FILENAME,
    build_report_figures,
    generate_profile_builder_report,
)
from pre_simulation.profile_builder.storage.store import FileStore
from pre_simulation.shared.contracts.end_to_end_contract import (
    agents_profile_builder_to_network_builder_path,
    profiles_profile_builder_to_memory_pathway_path,
)


def _config() -> SimpleNamespace:
    return SimpleNamespace(
        population=SimpleNamespace(
            N=4,
            variables=(
                SimpleNamespace(
                    variable="age",
                    values=(
                        SimpleNamespace(
                            value="18-24",
                            target_proportion=0.5,
                        ),
                        SimpleNamespace(
                            value="25-34",
                            target_proportion=0.5,
                        ),
                    ),
                ),
                SimpleNamespace(
                    variable="role",
                    values=(
                        SimpleNamespace(
                            value="worker",
                            target_proportion=0.75,
                        ),
                        SimpleNamespace(
                            value="manager",
                            target_proportion=0.25,
                        ),
                    ),
                ),
            ),
        )
    )


def _marginals(
    *,
    young: float,
    worker: float,
) -> list[dict[str, object]]:
    return [
        {
            "variable": "age",
            "value": "18-24",
            "target_proportion": 0.5,
            "realised_proportion": young,
        },
        {
            "variable": "age",
            "value": "25-34",
            "target_proportion": 0.5,
            "realised_proportion": 1.0 - young,
        },
        {
            "variable": "role",
            "value": "worker",
            "target_proportion": 0.75,
            "realised_proportion": worker,
        },
        {
            "variable": "role",
            "value": "manager",
            "target_proportion": 0.25,
            "realised_proportion": 1.0 - worker,
        },
    ]


def _stage1_snapshot(
    step: int,
    *,
    young: float,
    worker: float,
) -> dict[str, object]:
    return {
        "step": step,
        "accepted_count": step + 1,
        "alive_count": 12 - step,
        "lambda_t": 0.1 * (step + 1),
        "R_t": 0.05 * (step + 1),
        "best_e_inf": 0.25 / (step + 1),
        "fit_metrics": {
            "e_inf": 0.3 / (step + 1),
            "e_1": 0.2 / (step + 1),
            "e_count": 3 - step,
        },
        "ess": 8.0 - step,
        "rho": 0.8 - (0.1 * step),
        "marginals": _marginals(young=young, worker=worker),
    }


def _stage2_history() -> list[dict[str, object]]:
    rows = []
    for selected, event, young, worker in (
        (0, "started", 0.0, 0.0),
        (1, "selection", 1.0, 1.0),
        (2, "selection", 0.5, 1.0),
        (2, "completed", 0.5, 0.75),
    ):
        rows.append(
            {
                "phase": "stage2_mmr",
                "event": event,
                "selection_step": selected,
                "selected_count": selected,
                "remaining_candidates": 6 - selected,
                "fit_metrics": {
                    "e_inf": max(0.0, 0.5 - (0.2 * selected)),
                    "e_1": max(0.0, 0.3 - (0.1 * selected)),
                    "e_count": 4 - selected,
                },
                "last_score": 0.6 if event == "selection" else None,
                "last_relevance": 0.7 if event == "selection" else None,
                "last_redundancy": 0.2 if event == "selection" else None,
                "last_delta_l2": 1.5 if event == "selection" else None,
                "marginals": _marginals(young=young, worker=worker),
            }
        )
    return rows


def _runtime(
    agent_type: str,
    *,
    with_mmr: bool,
    with_rules: bool,
) -> OrderRuntime:
    rules = ()
    if with_rules:
        rules = (
            PruningRule(
                assignments=(("age", "18-24"), ("role", "manager")),
                source_path=None,
                reason="Confirmed combination is infeasible.",
                step_found=0,
            ),
            PruningRule(
                assignments=(("age", "25-34"), ("role", "worker")),
                source_path=("25-34", "worker"),
                reason="Viability review rejected the candidate.",
                step_found=1,
            ),
        )
    output = SimpleNamespace(
        source="stage2_mmr" if with_mmr else "stage1_success",
        total_steps=2,
        total_llm_calls=3,
        total_builder_calls=2,
        pruning_log=rules,
        profiles=(
            SimpleNamespace(
                path=("18-24", "worker"),
                narrative={"age": 20, "role": "worker"},
                raw_response="",
                step_accepted=0,
            ),
            SimpleNamespace(
                path=("18-24", "worker"),
                narrative={"age": 22, "role": "worker"},
                raw_response="",
                step_accepted=0,
            ),
            SimpleNamespace(
                path=("25-34", "worker"),
                narrative={"age": 28, "role": "worker"},
                raw_response="",
                step_accepted=1,
            ),
            SimpleNamespace(
                path=("25-34", "manager"),
                narrative={"age": 31, "role": "manager"},
                raw_response="",
                step_accepted=1,
            ),
        ),
    )
    state = SimpleNamespace(
        config=_config(),
        stage1_output=output,
        agent_type=agent_type,
    )
    runtime = OrderRuntime(
        order={
            "order_id": "O1",
            "agent_type": agent_type,
            "requirements": {"optimizer_input": {"population": {"N": 4}}},
        },
        status="completed",
        produced_count=4,
        result_state=state,
    )
    runtime.stage1_progress_history = [
        _stage1_snapshot(0, young=0.75, worker=0.5),
        _stage1_snapshot(1, young=0.5, worker=0.75),
    ]
    runtime.stage2_progress_history = _stage2_history() if with_mmr else []
    return runtime


def _document_text(document: Document) -> str:
    paragraphs = [paragraph.text for paragraph in document.paragraphs]
    cells = [
        cell.text
        for table in document.tables
        for row in table.rows
        for cell in row.cells
    ]
    return "\n".join(paragraphs + cells)


def _stable_docx_content(path: Path) -> dict[str, str]:
    with zipfile.ZipFile(path) as archive:
        names = [
            name
            for name in archive.namelist()
            if name == "word/document.xml" or name.startswith("word/media/")
        ]
        return {
            name: hashlib.sha256(archive.read(name)).hexdigest()
            for name in sorted(names)
        }


class ProfileBuilderReportTests(unittest.TestCase):
    def test_rich_profile_columns_keep_all_categoricals_before_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = FileStore(root_dir=directory)
            rows = store._order_profile_reporting_columns(
                [
                    {
                        "profile_index": 0,
                        "agent_type": "Resident",
                        "age": "18-24",
                        "step_accepted": 0,
                        "narrative_json": "{}",
                        "raw_response": "",
                    },
                    {
                        "profile_index": 1,
                        "agent_type": "Employer",
                        "industry": "health",
                        "step_accepted": 1,
                        "narrative_json": "{}",
                        "raw_response": "",
                    },
                ]
            )
        self.assertEqual(
            list(rows[0]),
            [
                "profile_index",
                "agent_type",
                "age",
                "industry",
                "step_accepted",
                "narrative_json",
                "raw_response",
            ],
        )

    def test_report_contains_agent_sections_rules_charts_and_tests(self) -> None:
        runtimes = [
            _runtime("Resident", with_mmr=False, with_rules=True),
            _runtime("Employer", with_mmr=True, with_rules=False),
        ]
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / REPORT_FILENAME
            generated = generate_profile_builder_report(
                destination,
                batch_run_id="run_fixture",
                order_runtimes=runtimes,
            )
            self.assertEqual(generated, destination.resolve())
            document = Document(generated)

        text = _document_text(document)
        self.assertEqual(document.sections[0].orientation, WD_ORIENT.LANDSCAPE)
        self.assertLess(
            text.index("Agent type: Resident"),
            text.index("Agent type: Employer"),
        )
        self.assertIn("50.00%", text)
        self.assertIn("Stage 1 Target Fit", text)
        self.assertIn("Stage 1 versus MMR Fit", text)
        self.assertIn("Stage 2/MMR was not run.", text)
        self.assertIn("Confirmed pre-run", text)
        self.assertIn("Runtime-discovered", text)
        self.assertIn("Iteration 2", text)
        self.assertIn("age=25-34; role=worker", text)
        self.assertIn("Viability review rejected the candidate.", text)
        self.assertIn("No pruning rules were applied.", text)
        self.assertIn("Total execution LLM calls", text)
        self.assertIn("Total iterations", text)
        self.assertIn("TVD", text)
        self.assertNotIn("Test Results", text)
        self.assertEqual(len(document.inline_shapes), 11)

    def test_report_chart_set_excludes_e_count(self) -> None:
        figures = build_report_figures(
            [
                _stage1_snapshot(0, young=0.75, worker=0.5),
                _stage1_snapshot(1, young=0.5, worker=0.75),
            ],
            _stage2_history(),
        )
        try:
            self.assertEqual(
                [figure.title for figure in figures],
                [
                    "Fit Convergence",
                    "Steering Dynamics",
                    "Population Health",
                    "Weight Degeneracy",
                    "Fit Convergence (MMR)",
                    "MMR Scoring Components",
                    "Pool Consumption",
                ],
            )
            labels = {
                line.get_label()
                for report_figure in figures
                for axis in report_figure.figure.axes
                for line in axis.get_lines()
            }
            self.assertNotIn("E_count", labels)
            self.assertIn("Maximum proportion error (E∞)", labels)
            self.assertIn("Average proportion error (E₁)", labels)
            self.assertIn("Best maximum error (best E∞)", labels)
            population_figure = next(
                report_figure.figure
                for report_figure in figures
                if report_figure.title == "Population Health"
            )
            population_axis = population_figure.axes[0]
            self.assertEqual(
                population_axis.get_ylabel(),
                "Natural log of count",
            )
            self.assertEqual(
                [line.get_label() for line in population_axis.get_lines()],
                ["ln(Accepted profiles)", "ln(Alive paths)"],
            )
            self.assertEqual(
                list(population_axis.get_lines()[0].get_ydata()),
                [math.log(1), math.log(2)],
            )
        finally:
            for report_figure in figures:
                report_figure.figure.clear()

    def test_repeated_generation_has_stable_document_content(self) -> None:
        runtimes = [_runtime("Resident", with_mmr=True, with_rules=True)]
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.docx"
            second = Path(directory) / "second.docx"
            generate_profile_builder_report(
                first,
                batch_run_id="run_fixture",
                order_runtimes=runtimes,
            )
            generate_profile_builder_report(
                second,
                batch_run_id="run_fixture",
                order_runtimes=runtimes,
            )
            self.assertEqual(
                _stable_docx_content(first),
                _stable_docx_content(second),
            )

    def test_incomplete_batch_does_not_invoke_report_generation(self) -> None:
        runtime = _runtime("Resident", with_mmr=False, with_rules=False)
        runtime.status = "failed"
        with tempfile.TemporaryDirectory() as directory:
            store = FileStore(root_dir=directory)
            with patch(
                "pre_simulation.profile_builder.storage.store.generate_profile_builder_report"
            ) as generator:
                with self.assertRaisesRegex(ValueError, "every Profile order"):
                    store.save_profile_order_batch(
                        batch_run_id="run_failed",
                        order_runtimes=[runtime],
                    )
                generator.assert_not_called()

    def test_successful_batch_save_returns_report_without_changing_result_schema(self) -> None:
        runtime = _runtime("Resident", with_mmr=False, with_rules=True)
        with tempfile.TemporaryDirectory() as directory:
            fake_module = (
                Path(directory)
                / "repo"
                / "pre_simulation"
                / "profile_builder"
                / "storage"
                / "store.py"
            )
            store = FileStore(root_dir=Path(directory) / "file-store")
            with patch(
                "pre_simulation.profile_builder.storage.store.__file__",
                str(fake_module),
            ):
                paths = store.save_profile_order_batch(
                    batch_run_id="run_success",
                    order_runtimes=[runtime],
                )

            report_path = Path(paths["profile_builder_report_docx"])
            self.assertTrue(report_path.is_file())
            self.assertEqual(report_path.name, REPORT_FILENAME)
            payload = load_stored_json(
                Path(paths["batch_result_json"]), expected_type=dict
            )
            self.assertEqual(
                payload["schema_version"],
                "profile_sampler_batch_result.v1",
            )
            self.assertNotIn("profile_builder_report", payload)
            self.assertIn("Agent type: Resident", _document_text(Document(report_path)))
            self.assertEqual(Path(paths["profiles_csv"]).name, "profiles.csv")
            self.assertEqual(
                Path(paths["parameter_history_csv"]).name,
                "parameter_history.csv",
            )
            self.assertEqual(
                Path(paths["stage1_target_fit_csv"]).name,
                "stage1_target_fit.csv",
            )
            self.assertNotIn("stage1_mmr_comparison_csv", paths)

    def test_project_publication_includes_and_overwrites_fixed_report(self) -> None:
        from pre_simulation.profile_builder.headless.runner import publish_profile_batch
        from pre_simulation.shared.project_manager.models import (
            PreSimulationProjectStore,
        )

        runtime = _runtime("Resident", with_mmr=False, with_rules=True)
        batch = SimpleNamespace(orders=[runtime])
        with tempfile.TemporaryDirectory() as directory:
            fake_module = (
                Path(directory)
                / "repo"
                / "pre_simulation"
                / "profile_builder"
                / "storage"
                / "store.py"
            )
            file_store = FileStore(root_dir=Path(directory) / "file-store")
            with patch(
                "pre_simulation.profile_builder.storage.store.__file__",
                str(fake_module),
            ):
                paths = file_store.save_profile_order_batch(
                    batch_run_id="run_first",
                    order_runtimes=[runtime],
                )

            project_store = PreSimulationProjectStore(
                Path(directory) / "projects"
            )
            project = project_store.ensure_default_project()
            first = publish_profile_batch(
                project_store=project_store,
                project_id=project.project_id,
                paths=paths,
                batch=batch,
                source={},
            )

            generate_profile_builder_report(
                paths["profile_builder_report_docx"],
                batch_run_id="run_second",
                order_runtimes=[runtime],
            )
            second = publish_profile_batch(
                project_store=project_store,
                project_id=project.project_id,
                paths=paths,
                batch=batch,
                source={},
            )

            self.assertEqual(first["publication_revision"], 1)
            self.assertEqual(second["publication_revision"], 2)
            publication = project_store.load_publication(
                project.project_id,
                "profile_builder",
            )
            self.assertIn("profile_builder_report", publication.artifacts)
            self.assertIn("profiles_csv", publication.artifacts)
            self.assertIn("parameter_history_csv", publication.artifacts)
            self.assertIn("stage1_target_fit_csv", publication.artifacts)
            self.assertIn(
                "profiles_profile_builder_memory_pathway_csv",
                publication.artifacts,
            )
            self.assertIn(
                "agents_profile_builder_network_builder_csv",
                publication.artifacts,
            )
            self.assertNotIn("stage1_mmr_comparison_csv", publication.artifacts)
            published_report = project_store.publication_artifact_path(
                project.project_id,
                "profile_builder",
                "profile_builder_report",
            )
            published_text = _document_text(Document(published_report))
            self.assertIn("Batch: run_second", published_text)
            self.assertNotIn("Batch: run_first", published_text)

    def test_mixed_batch_writes_ordered_tables_and_unchanged_downstream_rows(self) -> None:
        from pre_simulation.profile_builder.headless.runner import publish_profile_batch
        from pre_simulation.shared.project_manager.models import (
            PreSimulationProjectStore,
        )

        resident = _runtime("Resident", with_mmr=False, with_rules=False)
        employer = _runtime("Employer", with_mmr=True, with_rules=False)
        employer.order["order_id"] = "O2"
        with tempfile.TemporaryDirectory() as directory:
            fake_module = (
                Path(directory)
                / "repo"
                / "pre_simulation"
                / "profile_builder"
                / "storage"
                / "store.py"
            )
            store = FileStore(root_dir=Path(directory) / "file-store")
            with patch(
                "pre_simulation.profile_builder.storage.store.__file__",
                str(fake_module),
            ):
                paths = store.save_profile_order_batch(
                    batch_run_id="run_mixed",
                    order_runtimes=[resident, employer],
                )

            def read_rows(key: str) -> tuple[list[str], list[dict[str, str]]]:
                with Path(paths[key]).open(newline="", encoding="utf-8") as handle:
                    reader = csv.DictReader(handle)
                    return list(reader.fieldnames or []), list(reader)

            profile_fields, profiles = read_rows("profiles_csv")
            self.assertEqual(
                profile_fields,
                [
                    "profile_index",
                    "agent_type",
                    "age",
                    "role",
                    "step_accepted",
                    "narrative_json",
                    "raw_response",
                ],
            )
            self.assertEqual(
                [row["profile_index"] for row in profiles],
                [str(index) for index in range(8)],
            )
            parameter_fields, _parameters = read_rows("parameter_history_csv")
            self.assertEqual(parameter_fields[:2], ["order_id", "agent_type"])
            stage1_fields, stage1_rows = read_rows("stage1_target_fit_csv")
            self.assertEqual(
                stage1_fields,
                [
                    "agent_type",
                    "var_name",
                    "value",
                    "target",
                    "stage_1_achieved",
                    "stage_1_tvd",
                ],
            )
            self.assertEqual(
                list(dict.fromkeys(row["agent_type"] for row in stage1_rows)),
                ["Resident", "Employer"],
            )
            mmr_fields, mmr_rows = read_rows("stage1_mmr_comparison_csv")
            self.assertEqual(
                mmr_fields,
                [
                    "agent_type",
                    "var_name",
                    "value",
                    "target",
                    "stage_1_achieved",
                    "stage_2_achieved",
                    "improvement",
                    "stage_1_tvd",
                    "stage_2_tvd",
                ],
            )
            self.assertEqual({row["agent_type"] for row in mmr_rows}, {"Employer"})
            self.assertEqual(
                Path(paths["ready_for_infusion_csv"]).read_bytes(),
                Path(paths["profiles_profile_builder_memory_pathway_csv"]).read_bytes(),
            )
            network_fields, network_rows = read_rows(
                "agents_profile_builder_network_builder_csv"
            )
            self.assertEqual(network_fields, ["agent_id", "agent_type", "profile"])
            self.assertEqual(len(network_rows), 8)
            self.assertEqual(
                [row["agent_id"] for row in network_rows],
                [str(index) for index in range(8)],
            )
            manifest = json.loads(
                Path(paths["agent_grounding_manifest_json"]).read_text(
                    encoding="utf-8"
                )
            )
            batch_result = load_stored_json(
                Path(paths["batch_result_json"]), expected_type=dict
            )
            self.assertEqual(
                manifest["population_fingerprint"],
                batch_result["population_fingerprint"],
            )
            self.assertEqual(
                manifest["manifest_fingerprint"],
                batch_result["manifest_fingerprint"],
            )
            project_store = PreSimulationProjectStore(
                Path(directory) / "projects"
            )
            project = project_store.ensure_default_project()
            publish_profile_batch(
                project_store=project_store,
                project_id=project.project_id,
                paths=paths,
                batch=SimpleNamespace(orders=[resident, employer]),
                source={},
            )
            publication = project_store.load_publication(
                project.project_id,
                "profile_builder",
            )
            self.assertIn("stage1_mmr_comparison_csv", publication.artifacts)

    def test_manual_bundle_uses_table_files_and_creates_no_legacy_charts(self) -> None:
        runtime = _runtime("Resident", with_mmr=True, with_rules=False)
        state = runtime.result_state
        with tempfile.TemporaryDirectory() as directory:
            fake_module = (
                Path(directory)
                / "repo"
                / "pre_simulation"
                / "profile_builder"
                / "storage"
                / "store.py"
            )
            store = FileStore(root_dir=Path(directory) / "file-store")
            config = {
                "population": {
                    "N": 4,
                    "variables": [
                        {
                            "variable": variable.variable,
                            "values": [
                                {
                                    "value": value.value,
                                    "target_proportion": value.target_proportion,
                                }
                                for value in variable.values
                            ],
                        }
                        for variable in state.config.population.variables
                    ],
                }
            }
            run_payload = {
                "run_id": "run_manual",
                "agent_type": "Resident",
                "source": "stage2_mmr",
                "config": config,
                "profiles": [
                    store._serialise_profile(profile)
                    for profile in state.stage1_output.profiles
                ],
                "fit_metrics": runtime.stage1_progress_history[-1]["fit_metrics"],
                "metadata": {
                    "total_steps": 2,
                    "total_llm_calls": 3,
                    "total_builder_calls": 2,
                },
                "pruning_log": [],
            }
            with patch(
                "pre_simulation.profile_builder.storage.store.__file__",
                str(fake_module),
            ):
                paths = store.save_restructured_output(
                    "run_manual",
                    run_payload,
                    runtime.stage1_progress_history,
                    runtime.stage2_progress_history,
                )

            output_dir = Path(paths["output_dir"])
            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                {
                    "profiles.csv",
                    "ready_for_infusion.csv",
                    "parameter_history.csv",
                    "stage1_target_fit.csv",
                    "stage1_mmr_comparison.csv",
                    REPORT_FILENAME,
                },
            )
            self.assertNotIn("quality_csv", paths)
            self.assertNotIn("charts_dir", paths)
            self.assertNotIn("report_pdf", paths)
            self.assertFalse((output_dir / "final charts").exists())
            self.assertFalse((output_dir / "report").exists())
            with Path(paths["parameter_history_csv"]).open(
                newline="", encoding="utf-8"
            ) as handle:
                parameter_reader = csv.DictReader(handle)
                self.assertEqual(
                    list(parameter_reader.fieldnames or [])[:2],
                    ["order_id", "agent_type"],
                )

    def test_reporting_failure_does_not_replace_downstream_population(self) -> None:
        runtime = _runtime("Resident", with_mmr=False, with_rules=False)
        with tempfile.TemporaryDirectory() as directory:
            repo_root = Path(directory) / "repo"
            fake_module = (
                repo_root
                / "pre_simulation"
                / "profile_builder"
                / "storage"
                / "store.py"
            )
            memory_path = profiles_profile_builder_to_memory_pathway_path(
                repo_root,
                "run_existing",
            )
            network_path = agents_profile_builder_to_network_builder_path(
                repo_root,
                "run_existing",
            )
            memory_path.parent.mkdir(parents=True, exist_ok=True)
            network_path.parent.mkdir(parents=True, exist_ok=True)
            memory_path.write_bytes(b"previous-memory-population")
            network_path.write_bytes(b"previous-network-population")
            store = FileStore(root_dir=Path(directory) / "file-store")
            with (
                patch(
                    "pre_simulation.profile_builder.storage.store.__file__",
                    str(fake_module),
                ),
                patch(
                    "pre_simulation.profile_builder.storage.store.generate_profile_builder_report",
                    side_effect=OSError("report unavailable"),
                ),
            ):
                with self.assertRaisesRegex(OSError, "report unavailable"):
                    store.save_profile_order_batch(
                        batch_run_id="run_existing",
                        order_runtimes=[runtime],
                    )

            self.assertEqual(memory_path.read_bytes(), b"previous-memory-population")
            self.assertEqual(network_path.read_bytes(), b"previous-network-population")


class ProfileOrderHistoryTests(unittest.TestCase):
    def test_scheduler_records_stage_histories_and_ignores_builder_snapshots(self) -> None:
        runtime = _runtime("Resident", with_mmr=False, with_rules=False)
        runtime.status = "running"
        runtime.stage1_progress_history = []
        runtime.stage2_progress_history = []
        child = SimpleNamespace(state=runtime.result_state, phase="stage1")
        controller = ProfileOrderBatchController(
            batch_run_id="run_fixture",
            orders=[runtime],
            llm_descriptors={},
            controller_factory=lambda *_args: child,
            active_order_controller=child,
            status="running",
        )
        stage1 = _stage1_snapshot(0, young=0.75, worker=0.5)
        stage2 = _stage2_history()[0]
        builder = {"phase": "builder_progress", "profiles_built": 1}
        results = iter(
            [
                SimpleNamespace(
                    event_kind="stage1_progress",
                    snapshot=stage1,
                    run_complete=False,
                ),
                SimpleNamespace(
                    event_kind="stage1_progress",
                    snapshot=stage1,
                    run_complete=False,
                ),
                SimpleNamespace(
                    event_kind="stage2_progress",
                    snapshot=stage2,
                    run_complete=False,
                ),
                SimpleNamespace(
                    event_kind="builder_progress",
                    snapshot=builder,
                    run_complete=False,
                ),
            ]
        )

        for _index in range(4):
            advance_profile_order_batch(
                controller,
                advance_child=lambda *_args, **_kwargs: next(results),
            )

        self.assertEqual(runtime.stage1_progress_history, [stage1])
        self.assertEqual(runtime.stage2_progress_history, [stage2])


if __name__ == "__main__":
    unittest.main()
