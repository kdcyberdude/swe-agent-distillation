"""Bounded read-only profile of original saved receipts; no runtime activity."""
import hashlib
import json
from pathlib import Path
import statistics
from datetime import datetime, timezone

LAB = Path(__file__).resolve().parents[1]
ACTOR = LAB / "experiments/RESUMHEADBASEBOOT3"
GROUP = LAB / "experiments/FRESHHEADK6FASTAPI5BOOT3/group"


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def stats(values):
    return {"n": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values), "min": min(values), "max": max(values)}


def main():
    pins = {}

    def read(path):
        payload = path.read_bytes()
        pins[str(path.relative_to(LAB.parent))] = sha(payload)
        return payload

    calls = []
    http = GROUP / "attempt_00_seed_2026100480/actual_http_calls.jsonl"
    for line in read(http).splitlines():
        row = json.loads(line)
        if row.get("request_kind") == "agent" and len(calls) < 5:
            response = json.loads(row["response_body_utf8"])
            calls.append({"response_id": response["id"], "P": len(response["prompt_token_ids"]),
                          "T": len(response["choices"][0]["token_ids"]),
                          "response_sha256": row["response_body_sha256"]})
    terminals = {}
    wanted = {row["response_id"] for row in calls}
    # Only small terminal rows, never a full per-token capture traversal.
    for path in ACTOR.joinpath("capture").glob("terminal-*.json"):
        row = json.loads(path.read_bytes())
        if row["request_id"] in wanted:
            read(path)
            assert row["request_id"] not in terminals
            terminals[row["request_id"]] = row
    assert len(terminals) == 5
    for call in calls:
        terminal = terminals[call["response_id"]]
        native = terminal["native_request_id"]
        digest = sha(native.encode())[:24]
        positions = sorted(set(range(min(64, call["T"]))) |
                           set(range(max(0, call["T"] - 64), call["T"])))
        raw_times, gaps, sizes, worker_pid = {}, [], [], None
        first_paths = list(ACTOR.joinpath("capture").glob(f"current-head-raw-*-{digest}-0.json"))
        assert len(first_paths) == 1
        worker_pid = json.loads(first_paths[0].read_bytes())["pid"]
        for position in positions:
            raw_payload = read(ACTOR / "capture" / f"current-head-raw-{worker_pid}-{digest}-{position}.json")
            raw = json.loads(raw_payload)
            worker_pid = raw["pid"]
            committed_payload = read(ACTOR / "capture" / f"current-head-worker-{worker_pid}-{digest}-{position}.json")
            committed = json.loads(committed_payload)
            worker_payload = read(ACTOR / "capture" / f"worker-{worker_pid}-{digest}-{position}.json")
            worker = json.loads(worker_payload)
            assert raw["raw_logits_shape"] == [262144] and raw["raw_logits_dtype"] == "torch.bfloat16"
            assert raw["native_request_id"] == committed["native_request_id"] == worker["native_request_id"] == native
            assert raw["selected_token_id"] == committed["selected_token_id"] == worker["sampled_token_id"] == terminal["generated_token_ids"][position]
            assert committed["raw_current_receipt_sha256"] == sha(raw_payload)
            gaps.append((committed["time_ns"] - raw["time_ns"]) / 1e6)
            raw_times[position] = raw["time_ns"]
            sizes.append(len(raw_payload) + len(committed_payload) + len(worker_payload))
        adjacent = [(raw_times[p + 1] - stamp) / 1e6 for p, stamp in raw_times.items() if p + 1 in raw_times]
        call.update({"native_request_id": native, "worker_pid": worker_pid,
                     "terminal_pid": terminal["pid"], "sample_positions": positions,
                     "raw_to_commit_timestamp_ms": stats(gaps), "adjacent_raw_timestamp_ms": stats(adjacent),
                     "three_original_receipt_bytes": stats(sizes)})
    attempts = []
    for path in sorted(GROUP.glob("attempt_*/result.json"))[:5]:
        row = json.loads(read(path))
        assert row["status"] == "complete"
        attempts.append({"path": str(path.relative_to(LAB.parent)), "resolved": row["verification"]["resolved"],
                         "acting_calls": row["model_calls"], "acting_actions": row["usage"]["completion_tokens"],
                         "compactions": row["context_management"]["summary_count"],
                         "saved_result_elapsed_seconds": row["elapsed_seconds"]})
    refs = {
        "two_full_raw_vocabulary_D2H": ("adapters/native_current_head_capture_v1.py", [62, 104, 118]),
        "per_token_manifest_hash": ("adapters/native_current_head_capture_v1.py", [134]),
        "three_file_fsync": ("adapters/vllm30_capture_tap_v1.py", [16, 28]),
        "worker_synchronous_copy": ("adapters/vllm30_v2_capture_tap_v2.py", [74, 124]),
        "commit_timestamp_before_committed_fsync": ("adapters/native_current_head_capture_v1.py", [164, 165]),
        "output_queue_precedes_native_terminal": ("adapters/vllm30_v2_capture_staged_v5/vllm/v1/engine/output_processor.py", [728, 737]),
        "all_three_finish_on_subsequent_scheduler_cleanup": ("adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py", [1094, 1099, 1657]),
    }
    for relative, lines in refs.values():
        read(LAB / relative)
    read(ACTOR / "manifest.json")
    read(Path(__file__))
    count = sum(row["acting_actions"] for row in attempts)
    report = {"kind": "saved_native_current_head_capture_bounded_CPU_profile_v1",
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "observations": {"calls": calls, "sampled_token_triplets": sum(len(c["sample_positions"]) for c in calls),
                               "first_five_complete_attempts": attempts, "actor_manifest_bytes": (ACTOR / "manifest.json").stat().st_size},
              "source_inferences": {"first_five_actions": count, "per_token_fsync_calls": 3,
                                    "first_five_per_token_fsync_calls": count * 3,
                                    "full_raw_row_bytes": 262144 * 2,
                                    "raw_before_after_D2H_bytes_per_token": 262144 * 2 * 2,
                                    "first_five_raw_D2H_GiB": count / 1024},
              "limits": ["Timestamp intervals are observations, not isolated fsync or GPU compute measurements.",
                         "Raw timestamp follows native sampler, independent head scoring, full-row D2H/hash and manifest hash.",
                         "Raw-to-commit includes raw and worker fsync plus synchronous bookkeeping, and excludes committed-file fsync.",
                         "API terminal process differs from last-PP worker; an in-memory pending list cannot drain the other process.",
                         "Current source queues RequestOutput before terminal; any successor must gate before final queue publication.",
                         "All-three finish witnesses remain independently required and may appear after native terminal.",
                         "No speedup, live profiling, serving change, or GPU activity is claimed."],
              "minimal_future_profile_plan": ["At most first64 and last64 positions of five prescribed requests; collect counters in memory and publish once per request.",
                    "Measure monotonic durations separately for each full-row D2H, host byte/hash, manifest hash, independent head, each receipt write and fsync, and copy_event synchronization.",
                    "Preserve sampler/control/action/logprob/receipt payloads; no per-token telemetry files or per-token GPU synchronize additions.",
                    "Compare fresh baseline and reviewed successor on exactly the same fixed workload; report request and complete-cycle elapsed plus all existing strict gates."],
              "source_references": {k: {"path": str(LAB / p), "lines": lines} for k, (p, lines) in refs.items()},
              "source_and_evidence_sha256": pins, "CPU_only": True, "runtime_changes": 0}
    output = LAB / "reports/saved_native_current_head_capture_bounded_CPU_profile_v1.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"report": str(output), "sha256": sha(output.read_bytes()),
                      "sampled_token_triplets": report["observations"]["sampled_token_triplets"],
                      "source_evidence_pins": len(pins), "first_five_actions": count}))


if __name__ == "__main__":
    main()
