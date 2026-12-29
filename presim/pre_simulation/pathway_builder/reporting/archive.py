"""Build an atomic report package from verified run artifacts."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import ijson

from . import REPORT_VERSION
from .data import build_model, clean, SECRET_KEY, SECRET_VALUE, write_csv
from .document import make_charts, build_document
from .source import discover, file_hash, open_json, stamp, json_numbers


def copy_json(source, target):
    """Stream a scrubbed JSON copy, preserving original bytes when already clean."""
    target.parent.mkdir(parents=True, exist_ok=True)
    # Most published bundles are already credential-free. Avoid decompressing,
    # serialising and recompressing gigabytes of repetitive audit text needlessly.
    with open_json(source) as incoming:
        needs_scrubbing = any((event == "map_key" and SECRET_KEY.search(value))
                              or (event == "string" and SECRET_VALUE.search(value))
                              for _, event, value in ijson.parse(incoming))
    if not needs_scrubbing:
        shutil.copyfile(source, target)
        return False
    changed, stack, drop, skip = False, [], False, 0
    opener = gzip.open if target.suffix == ".gz" else open
    with open_json(source) as incoming, opener(target, "wt", encoding="utf-8") as outgoing:
        def before_value():
            if stack and stack[-1][0] == "array":
                if not stack[-1][1]:
                    outgoing.write(",")
                stack[-1][1] = False
        for _, event, value in ijson.parse(incoming):
            if skip:
                if event in {"start_map", "start_array"}: skip += 1
                elif event in {"end_map", "end_array"}: skip -= 1
                continue
            if drop:
                drop = False
                if event in {"start_map", "start_array"}: skip = 1
                continue
            if event == "map_key":
                if SECRET_KEY.search(value):
                    changed, drop = True, True
                    continue
                if not stack[-1][1]: outgoing.write(",")
                stack[-1][1] = False
                outgoing.write(json.dumps(value, ensure_ascii=False) + ":")
            elif event in {"start_map", "start_array"}:
                before_value()
                outgoing.write("{" if event == "start_map" else "[")
                stack.append(["map" if event == "start_map" else "array", True])
            elif event in {"end_map", "end_array"}:
                stack.pop(); outgoing.write("}" if event == "end_map" else "]")
            else:
                before_value()
                scrubbed = clean(json_numbers(value))
                changed = changed or (isinstance(value, str) and scrubbed != value)
                outgoing.write(json.dumps(scrubbed, ensure_ascii=False, allow_nan=False))
    if not changed:
        shutil.copyfile(source, target)
    return changed


def export_logs(catalog, directory, model):
    timeline = []
    if not catalog["logs"]:
        model["gaps"].append("Execution logs were not recorded or are no longer available.")
    for owner, path in catalog["logs"]:
        target = directory / "logs" / owner / ("progress.jsonl" if path.name == "pathway.jsonl" else path.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            copy_json(path, target)
            continue
        with path.open(encoding="utf-8", errors="replace") as incoming, target.open("w", encoding="utf-8") as outgoing:
            for line in incoming:
                if path.suffix == ".jsonl":
                    try:
                        value = clean(json.loads(line))
                    except ValueError:
                        model["gaps"].append(f"Incomplete log line omitted from {owner}/{path.name}.")
                        continue
                    outgoing.write(json.dumps(value, ensure_ascii=False) + "\n")
                    # Lifecycle events are compact; progress details stay in JSONL.
                    if path.name == "events.jsonl":
                        timeline.append({"source": owner, "time": value.get("time", ""),
                                         "phase": value.get("phase", ""), "message": value.get("message", "")})
                else:
                    outgoing.write(SECRET_VALUE.sub("[REDACTED]", line))
    timeline.sort(key=lambda row: (row["time"], row["source"]))
    write_csv(directory / "logs/execution_events.csv", timeline, ["time", "source", "phase", "message"])
    (directory / "logs/run_log.txt").write_text("\n".join(
        f"{row['time']} | {row['source']} | {row['phase']} | {row['message']}" for row in timeline) or "No recorded lifecycle events.\n", encoding="utf-8")


README = """Pathway generation report and results

The report compares final retained variable connectivity. Connection density is
100 * distinct connected variable pairs / (n * (n - 1) / 2), including isolated
canonical variables. A higher-order pathway connects every pair of its members;
repeated connections count once. Density is blank in CSV for fewer than two variables.
Density is not a count or a diversity score for pathway mechanisms.

agent_density.csv: exactly the four report comparison columns, with unrounded density.
density_components.csv: numerator, denominator, identifiers and retained mechanism counts.
request_parameters.csv: all recorded requested and effective order settings.
request_summary.csv: per-order outcomes, calibration and final-review metrics.
agent_summary.csv: recorded per-agent review metrics, explicitly separated by scope.
depth_diagnostics.csv: recorded calibration and production depth metrics.
sampling_summary.csv: candidate and selected groups, overlap and stopping diagnostics.
sampling_trace.csv: recorded optimisation steps.
variable_coverage.csv: each variable's frequency in selected groups at each depth.
charts/: the figures included in the Word report.
results/: original detailed pathways and simulation-ready results.
audit/<order>/: full saved pathway-record sets and pair comparisons. record_set
distinguishes raw_records, retained_records and removed_records. These are snapshots
of overlapping records, not additional pathways to sum. original_json retains every
recorded field. Calibration and production/final-review scopes are not additive.
source/: saved parent/child result bundles and metadata. Original JSON bytes are
preserved when credential-free; scrubbed copies are identified in manifest.json.
logs/: available run-associated events, progress, worker logs and a readable timeline.

Not-selected variable groups are sampling decisions, not removed generated pathways.
Missing diagnostic values are unavailable, not zero. Tokens/costs are never estimated.
manifest.json records file hashes, source hashes, schema version and historical gaps.
The manifest does not include its own hash. No generation state is modified.
"""


def build_archive(builder_dir, project_id, run_id, project_name, report_dir, progress=lambda message: None):
    report_dir = Path(report_dir)
    progress("Verifying completed run and child artifacts")
    catalog = discover(builder_dir, project_id, run_id)
    fingerprint = catalog["fingerprint"]
    archive_path = report_dir / f"{fingerprint}.zip"
    cache_manifest = report_dir / f"{fingerprint}.json"
    if archive_path.exists() and cache_manifest.exists():
        cached = json.loads(cache_manifest.read_text())
        if file_hash(archive_path) == cached["archive_sha256"]:
            return {**cached, "sources": catalog["sources"]}
    with tempfile.TemporaryDirectory(prefix="building-", dir=report_dir) as tmp:
        directory = Path(tmp)
        model = build_model(catalog, directory, project_id, project_name, progress)
        progress("Collecting result files and recorded logs")
        export_logs(catalog, directory, model)
        sanitised = []
        parent = catalog["parent"]
        result_dir = directory / "results"; result_dir.mkdir()
        for key in ("output.pathways_csv", "output.simulation_ready_csv"):
            source = parent["artifacts"].get(key)
            if source:
                shutil.copyfile(source, result_dir / source.name)
            else:
                model["gaps"].append(f"The original {key} was not recorded or is unavailable.")
        runs = {run["run_id"]: run for run in [parent] + catalog["orders"]}
        for rid, run in runs.items():
            progress(f"Packaging saved source files for {rid}")
            for key, source in run["artifacts"].items():
                if key == "input" or source.suffix not in {".json", ".gz"}:
                    continue
                # Per-agent manifests are redundant with the verified bundle and CSV.
                if "chat_profiles" in source.parts:
                    continue
                target = directory / "source" / rid / source.name
                if copy_json(source, target):
                    sanitised.append(target.relative_to(directory).as_posix())
            (directory / "source" / rid).mkdir(parents=True, exist_ok=True)
            (directory / "source" / rid / "run_metadata.json").write_text(json.dumps(clean(run["metadata"]), indent=2), encoding="utf-8")
        progress("Rendering density and diagnostic charts")
        figures = make_charts(model, directory / "charts")
        progress("Writing the Word report")
        build_document(model, figures, directory / "pathway_generation_report.docx")
        (directory / "README.txt").write_text(README, encoding="utf-8")
        # Keep a compact machine-readable report model for reproducibility/QA.
        (directory / "report_summary.json").write_text(json.dumps(clean(model), ensure_ascii=False, indent=2), encoding="utf-8")
        members = [{"path": path.relative_to(directory).as_posix(), "bytes": path.stat().st_size, "sha256": file_hash(path)}
                   for path in sorted(directory.rglob("*")) if path.is_file()]
        manifest = {"schema_version": REPORT_VERSION, "project_id": str(project_id), "run_id": run_id,
                    "fingerprint": fingerprint, "sources": [{"path": Path(x["path"]).relative_to(Path(builder_dir)).as_posix(),
                                                              "sha256": x["sha256"]} for x in catalog["sources"]],
                    "files": members, "sanitised_source_files": sanitised, "gaps": list(dict.fromkeys(model["gaps"]))}
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        progress("Compressing and verifying the download")
        pending = report_dir / f"{fingerprint}.zip.part"
        try:
            with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
                for path in sorted(directory.rglob("*")):
                    if path.is_file():
                        archive.write(path, path.relative_to(directory).as_posix(),
                                      compress_type=ZIP_STORED if path.suffix in {".gz", ".png", ".docx"} else ZIP_DEFLATED)
            for source in catalog["sources"]:
                if stamp(source["path"]) != source["stamp"] or file_hash(source["path"]) != source["sha256"]:
                    raise ValueError("Saved run files changed while preparing the report; prepare it again")
            os.replace(pending, archive_path)
        finally:
            pending.unlink(missing_ok=True)
    result = {"archive_path": str(archive_path), "archive_sha256": file_hash(archive_path),
              "fingerprint": fingerprint, "sources": catalog["sources"], "gaps": manifest["gaps"],
              "file_name": f"{run_id}_pathway_results_and_report.zip"}
    from pre_simulation.shared.worker_runtime.atomic_io import atomic_write_json
    atomic_write_json(cache_manifest, result)
    return result
