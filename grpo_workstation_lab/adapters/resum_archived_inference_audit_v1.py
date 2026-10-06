"""Read-only accounting of archived QAT inference; optionally save a new audit."""

import argparse
import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "benchmarks/results/resum"
OUTPUT = ROOT / "grpo_workstation_lab/experiments/RESUMARCHIVEDINFERENCEAUDIT1.json"
EXPERIMENTS = ("resum-smoke-v3", "resum-32k-compat-v1",
               "resum-native32k-graded-quality-v1", "resum-native32k-graded-quality-v2-httpx")


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def collect():
    sys.path[:0] = [str(ROOT / "benchmarks/patches"), str(ROOT / "benchmarks")]
    from resum_progress import episode_summary
    import native32k_graded_quality_rerun as native

    sources = {}

    def pin(path):
        name = str(path.relative_to(ROOT))
        if name not in sources:
            before = path.stat()
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError(f"Evidence changed while hashing: {path}")
            sources[name] = digest.hexdigest()
        return sources[name]

    index = json.loads((ROOT / "benchmarks/task_ids.json").read_text())
    rows = []
    for name in EXPERIMENTS:
        directory = RESULTS / name
        manifest = json.loads((directory / "manifest.json").read_text())
        saved = json.loads((directory / "report.json").read_text())
        plan = manifest["plan"]
        for filename in ("manifest.json", "report.json", "server_config_5090.json"):
            pin(directory / filename)
        for job in manifest["jobs"]:
            episode = directory / job["id"]
            result = json.loads((episode / "result.json").read_text())
            context = plan["arms"][job["arm"]]["context"]
            summary = episode_summary(result, episode, context)
            if result["status"] != "complete" or type(summary["resolved"]) is not bool:
                raise RuntimeError(f"Archived episode is not graded complete: {episode}")
            expected = (next(pair for pair in saved["pairs"] if pair["task"] == job["task"])["arms"][job["arm"]]
                        if "pairs" in saved else next(row for row in saved["episodes"] if row["id"] == job["id"]))
            if any(summary[key] != expected[key] for key in summary if key in expected):
                raise RuntimeError(f"Saved accounting differs from raw records: {episode}")
            cfg = json.loads((episode / "server_config.json").read_text())
            actual_context = int(cfg["argv"][cfg["argv"].index("--max-model-len") + 1])
            if actual_context != plan["server_context"]:
                raise RuntimeError(f"Server context differs from manifest: {episode}")
            if result.get("server_config_sha256") != pin(episode / "server_config.json"):
                raise RuntimeError(f"Result server snapshot hash differs: {episode}")
            requests = records(episode / "context_requests.jsonl")
            agent_requests = []
            request_count = 0
            ids_checked = 0
            missing_ids = Counter()
            for request in requests:
                request_count += 1
                ids = request.get("input_token_ids")
                if ids is None:
                    missing_ids[request["kind"]] += 1
                elif len(ids) != request["input_tokens"]:
                    raise RuntimeError(f"Counted request differs from captured IDs: {episode}")
                else:
                    ids_checked += 1
                if request["input_tokens"] + request["max_tokens"] > min(context, actual_context):
                    raise RuntimeError(f"Request exceeds context: {episode}")
                if request["kind"] == "agent":
                    if ids is None:
                        raise RuntimeError(f"Agent request lacks input IDs: {episode}")
                    agent_requests.append(ids)
            captures = 0
            for prompt, call in itertools.zip_longest(agent_requests, records(episode / "training_calls.jsonl")):
                if prompt is None or call is None or prompt != call["prompt_token_ids"]:
                    raise RuntimeError(f"Agent request/capture mismatch: {episode}")
                if prompt != call["response"]["prompt_token_ids"]:
                    raise RuntimeError(f"Server-returned prompt IDs differ: {episode}")
                captures += 1
            if captures != result["model_calls"]:
                raise RuntimeError(f"Agent capture count differs: {episode}")
            events_path = episode / "context_events.jsonl"
            events = list(records(events_path)) if events_path.exists() else []
            compactions = [event for event in events if event["event"] == "compaction"]
            summary_http = [call for call in records(episode / "llm_requests.jsonl")
                            if call["event"] == "model_call_completed" and
                            call["requested_parameters"].get("logprobs") is not True]
            summary_receipts = []
            for event, call in itertools.zip_longest(compactions, summary_http):
                if event is None or call is None or call["status"] != 200:
                    raise RuntimeError(f"Summary/HTTP completion mismatch: {episode}")
                usage = call["usage"]
                finish = call["response"]["finish_reason"]
                if (event["input_tokens"] != usage["prompt_tokens"] or
                        event["output_tokens"] != usage["completion_tokens"] or
                        event.get("finish_reason", finish) != finish):
                    raise RuntimeError(f"Summary/HTTP accounting differs: {episode}")
                summary_receipts.append({"source_end": event["source_end"], "call_id": call["call_id"],
                                         "finish_reason": finish,
                                         "summary_sha256": hashlib.sha256(event["summary"].encode()).hexdigest()})
            native_match = None
            if name.startswith("resum-native32k-graded-quality"):
                native_match = native.assess(plan, job) == expected
                if not native_match:
                    raise RuntimeError(f"Native auditor no longer reproduces row: {episode}")
            for filename in ("result.json", "context_requests.jsonl", "training_calls.jsonl",
                             "context_events.jsonl", "context_stats.json", "trajectory.json", "verification_pytest.log", "llm_requests.jsonl"):
                path = episode / filename
                if path.exists():
                    pin(path)
            rows.append({"experiment": name, **job, "canonical_task_number": index.index(job["task"]) + 1,
                         **summary, "actual_server_context": actual_context,
                         "request_reservations_checked": request_count,
                         "counted_request_id_lengths_checked": ids_checked,
                         "request_input_ids_absent_by_kind": dict(missing_ids),
                         "agent_response_prompt_ids_checked": captures,
                         "agent_exit": result.get("exit", {}).get("exit_status"),
                         "native_auditor_exact_row_match": native_match,
                         "summary_finish_reasons": dict(Counter(row["finish_reason"] for row in summary_receipts)),
                         "summary_http_usage_receipts": summary_receipts,
                         "compaction_source_ends": [event["source_end"] for event in compactions]})
    costs = defaultdict(lambda: defaultdict(float))
    for row in rows:
        if row["experiment"] == "resum-smoke-v3":
            for key in ("model_calls", "prompt_tokens", "completion_tokens", "summary_count",
                        "summary_input_tokens", "summary_output_tokens", "summary_seconds", "elapsed_seconds", "resolved"):
                costs[row["arm"]][key] += row[key] or 0
    evidence = RESULTS / "resum-smoke-v3/assessment_evidence_sha256.json"
    archived_hashes = json.loads(evidence.read_text())["files"]
    drift = [name for name, expected in archived_hashes.items() if pin(ROOT / name) != expected]
    pin(evidence)
    for name, filename in ((EXPERIMENTS[0], "scientific_assessment.md"),
                           (EXPERIMENTS[2], "independent_assessment.md"),
                           (EXPERIMENTS[3], "independent_assessment.md")):
        path = RESULTS / name / filename
        text = path.read_text()
        pin(path)
        if name != EXPERIMENTS[0] and any(pin(RESULTS / name / f) not in text for f in ("manifest.json", "report.json")):
            raise RuntimeError(f"Semantic assessment links differ: {path}")
    for path in (Path(__file__).resolve(), ROOT / "benchmarks/resum_progress.py", Path(native.__file__),
                 ROOT / "benchmarks/patches/native32k_summary_retest.py"):
        pin(path)
    return {"schema_version": 1, "observed_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "CPU read-only audit of 31 archived QAT inference episodes; no model load or old artifact mutation.",
            "episodes": rows, "smoke_arm_cost_totals": dict(costs), "source_sha256": sources,
            "smoke_assessment_hash_drift": drift,
            "interpretation": ["Summary fidelity remains the cited semantic review, not a new automated truth test.",
                               "Archived summary requests omit input IDs; their reservation counts are checked, but exact summary input-ID alignment is not proven here.",
                               "Different GPU groups and divergent trajectories prevent causal quality or speed claims.",
                               "Native 32768 serving and accounting do not qualify 32768 input plus 32768 output or training.",
                               "Aligned QAT captures do not prove BF16 learner policy density or authorize real GRPO."]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    report = collect()
    if args.write:
        with OUTPUT.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(json.dumps({"output": str(OUTPUT) if args.write else None,
                      "episodes": len(report["episodes"]), "smoke_costs": report["smoke_arm_cost_totals"],
                      "assessment_hash_drift": report["smoke_assessment_hash_drift"]}))
