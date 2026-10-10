"""Default-off sustained cohort accounting; no framework import or GPU worker."""
from datetime import datetime
import json
import math

MIN_SECONDS, MAX_SECONDS, MAX_UPDATES, WHOLE_JOB_SECONDS = 600, 900, 512, 1200


def require(ok, message):
    if not ok:
        raise ValueError(message)


def expected_counts(updates):
    require(type(updates) is int and 1 <= updates <= MAX_UPDATES, "Bounded actual productive update count")
    return {"outer_entries": 120 * (updates + 1), "private_VJPs": 700 * (updates + 1),
            "raw_gathers": 119 + 118 * updates, "phase_entries": 2 * (updates + 1),
            "strict_regions": {"warmup": 120, "productive": 120 * updates},
            "attention_backward_calls": 60 * (updates + 1),
            "False5_backward_returns": 60 * (updates + 1),
            "regions_restored_before_accumulation": 120 * (updates + 1)}


class SustainedCohort:
    def __init__(self, batches, *, enabled=False):
        require(type(enabled) is bool and len(batches) == 6, "Explicit default-off original six-batch cohort")
        self.batches, self.enabled = batches, enabled
        self.completed_updates, self.initial_sha = 0, None
        self.started, self.done, self.rows, self.start_boundary, self.end_boundary = False, False, [], None, None

    def repetitions(self):
        require(self.enabled, "Root must admit the new sustained cohort before any learner execution")
        yield 0  # original separate warmup
        for step in range(1, MAX_UPDATES + 1):
            if self.done:
                return
            require(self.completed_updates == step - 1, "Every yielded step must complete exactly once")
            yield step
        require(self.done, "512-update bound reached before a qualifying duration; no sustained success")

    def begin(self, boundary):
        require(self.enabled and not self.started and self.completed_updates == 0, "One boundary after warm/reset")
        self.started, self.start_boundary = True, dict(boundary)

    def marker(self, step, batch, digest, initial_sha, targets):
        require(1 <= step <= MAX_UPDATES and step == self.completed_updates + 1
                and batch == (step - 1) % 6, "Original-order batch cycling and monotonic actual Adam steps")
        expected = self.batches[batch]
        require(digest == expected["sha256"] and targets == expected["global_target_tokens"]
                and len(initial_sha) == 64, "Exact frozen corpus and common initial adapter identity")
        if self.initial_sha is None:
            self.initial_sha = initial_sha
        require(initial_sha == self.initial_sha, "Initial adapter identity cannot change between productive updates")

    def complete(self, step, row, boundary, decision):
        """Boundary/decision come from the root's coordinated completion gate.

        decision contains the same root update-completion time on all six ranks.
        The gate must execute after original row/check/output work and include its
        control collective inside the final productive interval.
        """
        if step == 0:
            require(not self.started and self.completed_updates == 0 and row["optimizer_step"] == 1,
                    "Warmup Adam is discarded and never credited as productive work")
            return
        require(self.started and not self.done and step == self.completed_updates + 1
                and row["optimizer_step"] == step and row["repetition"] == step
                and row["batch_index"] == (step - 1) % 6, "One genuine complete Adam update")
        require(len(json.dumps(row, allow_nan=False).encode()) <= 32768,
                "Scalar metadata only, at most 32KiB per update; no retained tensor snapshots")
        batch = self.batches[row["batch_index"]]
        require(row["batch_sha256"] == batch["sha256"]
                and row["global_input_tokens"] == batch["global_input_tokens"]
                and row["global_target_tokens"] == batch["global_target_tokens"]
                and math.isfinite(row["useful_model_training_flops_estimate"])
                and row["useful_model_training_flops_estimate"] > 0, "Original useful work and token accounting")
        elapsed = decision["root_complete_seconds"]
        require(decision["step"] == step and math.isfinite(elapsed) and elapsed >= 0
                and (not self.rows or elapsed > self.rows[-1]["root_complete_seconds"]),
                "Shared monotonic completion receipt")
        status = -1 if elapsed > MAX_SECONDS else 1 if elapsed >= MIN_SECONDS else 0
        require(decision["status"] == status, "Root decision must use the admitted duration bounds")
        require(status != -1, "Productive 900-second bound exceeded; no sustained success")
        self.completed_updates = step
        self.rows.append({**row, "root_complete_seconds": elapsed, "completion_boundary": dict(boundary)})
        if status == 1:
            require(boundary["seconds"] <= MAX_SECONDS and boundary["seconds"] >= elapsed,
                    "Control/check overhead included without exceeding the productive cap")
            self.done, self.end_boundary = True, dict(boundary)

    def finish(self):
        require(self.done and self.started and MIN_SECONDS <= self.end_boundary["seconds"] <= MAX_SECONDS,
                "Sustained cohort ends only after its first qualifying complete update")
        return {"updates": self.completed_updates, "productive_seconds": self.end_boundary["seconds"],
                "start_boundary": self.start_boundary, "end_boundary": self.end_boundary,
                "counts": expected_counts(self.completed_updates),
                "cohort": "original six batches repeated as a new sustained corpus/epoch cohort",
                "DRAM_bandwidth": None, "PCIe_bandwidth": None, "P2P_bandwidth": None,
                "training_quality_qualified": False, "sustained_MFU_qualified": False}


def root_stop_decision(torch, dist, rank, device, step, root_complete_seconds):
    """Future hook: one explicit counted control broadcast, no framework import.

    Rank 0 supplies the completion clock; peers never make independent stop
    decisions. This default-group broadcast is part of productive elapsed time.
    """
    status = -1 if root_complete_seconds > MAX_SECONDS else 1 if root_complete_seconds >= MIN_SECONDS else 0
    value = torch.tensor([step, status, root_complete_seconds] if rank == 0 else [0, 0, 0],
                         dtype=torch.float64, device=device)
    dist.broadcast(value, src=0)
    actual_step, actual_status, seconds = value.tolist()
    require(actual_step == step, "All six ranks finish the same learner step")
    return {"step": int(actual_step), "status": int(actual_status), "root_complete_seconds": seconds}


def account(rows_per_rank, seconds, nominal_dense_BF16_flops, board_energy):
    require(len(rows_per_rank) == 6 and MIN_SECONDS <= seconds <= MAX_SECONDS
            and nominal_dense_BF16_flops > 0, "Six-rank productive interval and full allocated capacity")
    updates = len(rows_per_rank[0])
    require(1 <= updates <= MAX_UPDATES and all(len(rows) == updates for rows in rows_per_rank),
            "Equal actual all-rank update count")
    work, input_tokens, targets = 0, 0, 0
    boundaries, prefix_work, gaps = [0.], [0.], []
    for i in range(updates):
        rows = [rank[i] for rank in rows_per_rank]
        require(all(r["optimizer_step"] == r["repetition"] == i + 1
                    and r["batch_index"] == i % 6 and r["batch_sha256"] == rows[0]["batch_sha256"]
                    and r["root_complete_seconds"] == rows[0]["root_complete_seconds"] for r in rows),
                "No duplicate replay, skipped Adam step or cross-rank batch/time mismatch")
        current = sum(r["useful_model_training_flops_estimate"] for r in rows)
        require(math.isfinite(current) and current > 0, "Finite useful FLOPs from original per-rank hooks")
        work += current
        prefix_work.append(work)
        if i:
            gaps.append((datetime.fromisoformat(rows[0]["started_utc"])
                         - datetime.fromisoformat(rows_per_rank[0][i-1]["ended_utc"])).total_seconds())
        input_tokens += rows[0]["global_input_tokens"]; targets += rows[0]["global_target_tokens"]
        boundaries.append(rows[0]["root_complete_seconds"])
    require(boundaries[-1] >= MIN_SECONDS and boundaries[-2] < MIN_SECONDS and seconds >= boundaries[-1],
            "First complete update after 600 seconds and all final control overhead included")
    windows = []
    for end in range(1, updates + 1):
        eligible = [i for i in range(end) if boundaries[end] - boundaries[i] >= 60]
        if eligible:
            begin = max(eligible)
            elapsed = boundaries[end] - boundaries[begin]
            windows.append({"first_step": begin + 1, "last_step": end, "seconds": elapsed,
                            "MFU_percent": 100 * (prefix_work[end] - prefix_work[begin]) / elapsed / nominal_dense_BF16_flops})
    require(board_energy is None or board_energy["seconds"] == seconds,
            "Six-board power must use the identical full productive interval")
    return {"updates": updates, "seconds": seconds, "useful_flops": work,
            "input_tokens": input_tokens, "target_tokens": targets,
            "MFU_percent": 100 * work / seconds / nominal_dense_BF16_flops,
            "shorter_update_aligned_windows": windows, "inter_update_gaps_seconds": gaps, "board_energy": board_energy,
            "DRAM_bandwidth": None, "PCIe_bandwidth": None, "P2P_bandwidth": None,
            "qualification": "New sustained corpus/epoch measurement only; no broad training-quality qualification"}
