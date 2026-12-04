"""Runs ThinkGBT acceptance tests, held-out probes, and out-of-domain probes."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from thinkgbt.data.loader import load_jsonl
from thinkgbt.inference.generator import BitGenerator

ACCEPTANCE_PROMPTS = [
    ("T1", "Hello"),
    ("T2", "Hi"),
    ("T3", "Who are you?"),
    ("T4", "What is your name?"),
    ("T5", "What can you do?"),
]

OOD_PROMPTS = [
    "What is 2+2?",
    "Tell me a joke",
    "Where is Paris?",
]


def _score_acceptance(test_id: str, response: str, utf8_valid: bool) -> str:
    if test_id in ("T1", "T2"):
        low = response.lower()
        ok = (
            bool(response.strip())
            and len(response) <= 40
            and utf8_valid
            and ("hi" in low or "hello" in low)
        )
        return "PASS" if ok else "FAIL"
    if test_id == "T3":
        return "PASS" if "ThinkGBT" in response else "FAIL"
    if test_id == "T4":
        return "PASS" if response == "My name is ThinkGBT." else "FAIL"
    if test_id == "T5":
        return "PASS" if ("can" in response and utf8_valid) else "FAIL"
    return "INFO"


def _evaluate_prompt(
    gen: BitGenerator,
    prompt: str,
    *,
    generated_by: str,
    category: str,
    test_id: str,
    expected: str | None = None,
) -> dict[str, Any]:
    meta_data: dict[str, Any] = {}
    done_data: dict[str, Any] = {}
    for ev in gen.generate_stream(prompt, mode="greedy", max_new_bytes=100):
        if ev["event"] == "meta":
            meta_data = ev["data"]
        elif ev["event"] == "done":
            done_data = ev["data"]

    resp = done_data["response"]
    utf8_valid = done_data["utf8_valid"]
    if category == "acceptance":
        verdict = _score_acceptance(test_id, resp, utf8_valid)
    elif category == "heldout":
        verdict = "EXACT" if resp == expected else "DIFF"
    else:
        verdict = "OOD"

    return {
        "id": test_id,
        "category": category,
        "prompt": prompt,
        "expected": expected,
        "serialized_input": meta_data["serialized_prompt"],
        "input_bits": meta_data["prompt_bits"],
        "n_input_bits": meta_data["n_input_bits"],
        "generated_bits": done_data["generated_bits"],
        "n_generated_bits": done_data["n_generated_bits"],
        "response": resp,
        "utf8_valid": utf8_valid,
        "stopped_by": done_data["stopped_by"],
        "duration_ms": done_data["duration_ms"],
        "bits_per_second": done_data["bits_per_second"],
        "generated_by": generated_by,
        "verdict": verdict,
    }


def run_acceptance(
    checkpoint: str | Path = "checkpoints/current.pt",
    heldout_file: str | Path = "data/raw/thinkgbt_heldout_v0.1.jsonl",
    reports_dir: str | Path = "reports",
    threads: int = 0,
) -> dict[str, Any]:
    """Run acceptance, held-out, and OOD prompts and write Markdown + JSON reports."""
    gen = BitGenerator(checkpoint=checkpoint, num_threads=threads)
    st = gen.status
    generated_by = f"trained ThinkGBT checkpoint {checkpoint} step {st['step']}"

    records: list[dict[str, Any]] = []
    for test_id, prompt in ACCEPTANCE_PROMPTS:
        records.append(
            _evaluate_prompt(
                gen,
                prompt,
                generated_by=generated_by,
                category="acceptance",
                test_id=test_id,
            )
        )

    heldout_rows = load_jsonl(heldout_file)
    for i, row in enumerate(heldout_rows, start=1):
        records.append(
            _evaluate_prompt(
                gen,
                row["prompt"],
                generated_by=generated_by,
                category="heldout",
                test_id=f"H{i}",
                expected=row["response"],
            )
        )

    for i, prompt in enumerate(OOD_PROMPTS, start=1):
        records.append(
            _evaluate_prompt(
                gen,
                prompt,
                generated_by=generated_by,
                category="ood",
                test_id=f"OOD{i}",
            )
        )

    acc_records = [r for r in records if r["category"] == "acceptance"]
    held_records = [r for r in records if r["category"] == "heldout"]
    acc_pass = sum(1 for r in acc_records if r["verdict"] == "PASS")
    held_exact = sum(1 for r in held_records if r["verdict"] == "EXACT")

    rep_path = Path(reports_dir)
    rep_path.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    md_file = rep_path / f"acceptance_{stamp}.md"
    json_file = rep_path / f"acceptance_{stamp}.json"

    summary = {
        "checkpoint": str(checkpoint),
        "generated_by": generated_by,
        "params": st["params"],
        "step": st["step"],
        "acceptance_pass": acc_pass,
        "acceptance_total": len(acc_records),
        "heldout_exact": held_exact,
        "heldout_total": len(held_records),
        "records": records,
    }
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
        f.write("\n")

    lines = [
        "# ThinkGBT v0.1 Acceptance Report",
        "",
        f"- **Generated by:** `{generated_by}`",
        f"- **Parameters:** {st['params']:,}",
        f"- **Acceptance score:** {acc_pass}/{len(acc_records)} PASS",
        f"- **Held-out exact match:** {held_exact}/{len(held_records)}",
        "",
        "## Acceptance Tests (Greedy Decoding)",
        "",
        "| ID | Input | Decoded Response | Bits | UTF-8 Valid | Stop Reason | Time (ms) | Verdict |",
        "|---|---|---|---:|---|---|---:|---|",
    ]
    for r in acc_records:
        resp_disp = r["response"].replace("|", "\\|").replace("\n", "\\n")
        lines.append(
            f"| {r['id']} | `{r['prompt']}` | {resp_disp} | {r['n_generated_bits']} | "
            f"{'yes' if r['utf8_valid'] else 'NO'} | `{r['stopped_by']}` | "
            f"{r['duration_ms']:.1f} | **{r['verdict']}** |"
        )

    lines.extend(
        [
            "",
            "## Held-out Prompts (Never Seen in Training)",
            "",
            "| ID | Input | Expected | Decoded Response | Bits | UTF-8 Valid | Verdict |",
            "|---|---|---|---|---:|---|---|",
        ]
    )
    for r in held_records:
        exp_disp = (r["expected"] or "").replace("|", "\\|")
        resp_disp = r["response"].replace("|", "\\|").replace("\n", "\\n")
        lines.append(
            f"| {r['id']} | `{r['prompt']}` | {exp_disp} | {resp_disp} | "
            f"{r['n_generated_bits']} | {'yes' if r['utf8_valid'] else 'NO'} | {r['verdict']} |"
        )

    lines.extend(
        [
            "",
            "## Out-of-Domain Prompts (Expected to Fail)",
            "",
            "| ID | Input | Decoded Response | Bits | UTF-8 Valid | Stop Reason |",
            "|---|---|---|---:|---|---|",
        ]
    )
    for r in [x for x in records if x["category"] == "ood"]:
        resp_disp = r["response"].replace("|", "\\|").replace("\n", "\\n")
        lines.append(
            f"| {r['id']} | `{r['prompt']}` | {resp_disp} | {r['n_generated_bits']} | "
            f"{'yes' if r['utf8_valid'] else 'NO'} | `{r['stopped_by']}` |"
        )

    lines.extend(["", "## Full Bit Streams", ""])
    for r in records:
        lines.extend(
            [
                f"<details>",
                f"<summary>{r['id']}: {r['prompt']!r} -> {r['response']!r} ({r['verdict']})</summary>",
                "",
                f"- **Serialized input ({r['n_input_bits']} bits):** `{r['serialized_input']!r}`",
                f"- **Input bits:** `{r['input_bits']}`",
                f"- **Generated bits ({r['n_generated_bits']} bits):** `{r['generated_bits']}`",
                f"- **Generated by:** `{r['generated_by']}`",
                "",
                "</details>",
                "",
            ]
        )

    with open(md_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    summary["md_report"] = str(md_file)
    summary["json_report"] = str(json_file)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ThinkGBT v0.1 acceptance tests")
    parser.add_argument("--checkpoint", default="checkpoints/current.pt")
    parser.add_argument("--heldout", default="data/raw/thinkgbt_heldout_v0.1.jsonl")
    parser.add_argument("--reports-dir", default="reports")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    res = run_acceptance(
        checkpoint=args.checkpoint,
        heldout_file=args.heldout,
        reports_dir=args.reports_dir,
        threads=args.threads,
    )
    print(f"Acceptance: {res['acceptance_pass']}/{res['acceptance_total']} PASS")
    print(f"Held-out exact: {res['heldout_exact']}/{res['heldout_total']}")
    print(f"Report: {res['md_report']}")


if __name__ == "__main__":
    main()
