import json
from pathlib import Path

FORBIDDEN_IMPORTS = [
    "transformers",
    "openai",
    "anthropic",
    "google.generativeai",
    "requests",
    "torch.hub",
]


def _iter_source_files(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            if p.suffix in {".py", ".html", ".js", ".css"}:
                yield p


def test_no_forbidden_libraries_in_package_or_web():
    for folder in [Path("thinkgbt"), Path("web")]:
        for path in _iter_source_files(folder):
            text = path.read_text(encoding="utf-8")
            for mod in FORBIDDEN_IMPORTS:
                assert f"import {mod}" not in text, f"Forbidden import {mod} in {path}"
                assert f"from {mod}" not in text, f"Forbidden import {mod} in {path}"


def test_inference_and_web_do_not_reference_dataset_or_canned_responses():
    with open("data/raw/thinkgbt_conversations_v0.1.jsonl", encoding="utf-8") as f:
        canonical_responses = {json.loads(line)["response"] for line in f}
    assert len(canonical_responses) == 11

    for folder in [Path("thinkgbt/inference"), Path("web")]:
        for path in _iter_source_files(folder):
            text = path.read_text(encoding="utf-8")
            assert "data/raw" not in text, f"Dataset path referenced in {path}"
            assert "thinkgbt_conversations" not in text, f"Dataset file referenced in {path}"
            assert "thinkgbt_heldout" not in text, f"Heldout file referenced in {path}"
            for resp in canonical_responses:
                assert resp not in text, f"Canonical response {resp!r} found in {path}"
