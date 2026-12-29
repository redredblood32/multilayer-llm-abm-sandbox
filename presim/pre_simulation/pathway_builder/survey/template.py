"""Packaged input workbook: the first sheet round-trips through survey ingestion."""
from pathlib import Path


def template_bytes():
    return (Path(__file__).parent / "assets" / "survey_template.xlsx").read_bytes()
