# Hardware-aware rank placement: source-only feasibility

Feasible as a new immutable route with a separately qualified numerical cohort. It is not available by changing the existing `--assignment` flag. No worker implementation, placement policy or GPU experiment is delivered here; expected speed gain remains unknown.

The current selected source rejects non-original assignment for varying batches at [line106](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py:106). Its existing balanced branch explicitly requires E2B at [line119](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py:119). First-batch selection uses `order[rank::world]` at [line126](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py:126), while the remaining five batches bypass that order and use `batch["examples"][rank::world]` at [line266](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py:266). Reusing the old balanced mode or changing only first-batch ordering would produce an incomplete and misleading placement experiment.

The minimal new route needs one admitted six-element bijection per global batch. Keep the original fixture document and canonical batch digests unchanged; select each intact example by its index rather than rewriting or reordering the document. Apply the admitted order to both batch0 and batches1–5. Each rank still receives exactly one example, and every original example occurs exactly once per global update. Record the per-batch orders, GPU UUID allocation, placement-policy pin, original batch hashes and a distinct truthful placement/cohort field in results and admission. Existing original-assignment closure predicates must not be weakened or misrepresented.

The preserved invariants are:

- Exact input IDs and supervised suffix positions `range(loss_start, len(input_ids))`, not only token counts. Keep each example intact; no truncation, packing, mask change, omission, duplication or movement between global batches.
- The real [BatchSchedule](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/varying_input.py:6) contract checks six batches, six examples per batch,36 distinct instances, token/mask counts and canonical batch digests. Keep this helper unchanged.
- Loss remains `-logprobs.sum() * world / data["global_target_tokens"]` at [line328](/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py:328). With world6 and the unchanged collective mean reduction, this gives the sum of all supervised-token losses divided by the same global target count. A per-rank or per-example mean would change the objective.
- The schedule remains warmup0 on batch0, then productive updates1–6 on batches0–5. `reset = not args.trajectory or repetition <= 1` preserves restoration of initial adapters and a fresh `AdamW(parameters, lr=1e-5)` before update1, followed by six continuous learner updates. Keep zero-grad, finite checks, LoRA-A checks, norm all-reduce, clip `min(1., 1./norm)`, optimizer step, final synchronization, state export and common native quality scoring unchanged.
- Keep model, source initializer, LoRA, precision, world6, all six GPU UUIDs, forward/backward kernels and workload bounds unchanged. A permutation must fit each selected board's memory/length envelope; current source caps31B trajectory lengths at2048.

The measured motivation is workload/shape imbalance, with hardware context supplied by root: batch5 puts1935 input tokens on rank3 and1253 on rank4, both RTX4090. Their direct nested-attention GPU unions are3.205s versus1.534s; NCCL unions are0.073s versus10.017s. The other four ranks differ as well. This suggests estimating per-example time on each actual board, including attention's nonlinear length cost and linear/projection work, rather than sorting by length alone. The measured intervals do not prove which rank is the distributed GPU critical path or how much time a placement would save.

The cheapest pre-training proof passed on CPU46:

1. Read and pin the actual selected source and real CPU-only schedule helper, without reading the actual token fixture. Parse source as AST; verify the exact assignment restrictions, selection sites, loss scaling, reset/Adam and clip/step expressions.
2. Execute only the actual three-statement tensor-construction AST block with a tiny fake `torch.tensor/arange` implementation on six synthetic ranks. This imports no framework and verifies the existing batch0 plus five subsequent selection behavior.
3. Exercise all720 bijections independently for each of six synthetic batches:4,320 cases preserve exact synthetic IDs/masks, global counts and batch hashes. Exact rational world6-weighted loss followed by mean reduction preserves the symbolic global objective. Check malformed duplicate, out-of-range and short orders fail the required bijection predicate. Verify warmup/update indices `[0,0,1,2,3,4,5]` and six-update totals with the real BatchSchedule.

```json
{
  "CPU": 46,
  "math_threads": 1,
  "AS_limit_bytes": 268435456,
  "alarm_seconds": 60,
  "CPU_seconds": 0.0391859269948327,
  "actual_source_block_fake_execution_rank_cases": 6,
  "synthetic_per_batch_bijection_cases": 4320,
  "synthetic_bad_permutations_rejected_by_contract": 3,
  "global_objective_identity": "Exact rational arithmetic after unchanged world6 scaling and mean reduction",
  "actual_fixture_tokens_read": 0,
  "framework_GPU_calls": 0,
  "training_updates": 0,
  "qualification_all_false": true
}
```

This is a semantic/source feasibility proof, not a numerical or training-quality result. Moving inputs between ranks changes hardware-dependent contractions, gradient shards and floating-point distributed reduction order. Existing per-rank represented-input VJP references and exact state digests cannot automatically qualify the new placement; keep differences diagnostic and prepare matching affected references where needed. The source initializer and semantic fixture can be reused only after exact invariants join. Follow targeted numerical checks and a genuine update with a bounded fresh matched trajectory/control and appropriate pilot quality. A different rank placement needs a distinct numerical/performance cohort, even if the global objective is mathematically unchanged. Do not compound its potential percentage with a different baseline.

No actual placement was generated or implemented. The next useful action is source-only preparation of a fixed per-batch placement candidate and its inverse/admission proof after the current transfer experiment, unless root chooses an independent diagnostic slot. Numerical, pilot, performance, broader-quality and hardware-limit qualification all remain held.

Pinned source/evidence:

```json
[
  {
    "path": "/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31_packed_gpu_retention_selected_worker_snapshot_resume_20261008.py",
    "bytes": 36522,
    "sha256": "cf3e42bef594938fd104645cf31c4993a28a2aea435dcdf9073bbbf36ea53746"
  },
  {
    "path": "/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/varying_input.py",
    "bytes": 3573,
    "sha256": "2913f670ef424ce538fb112f8ade1304327c5cbe125d08fedec438988440cc5f"
  },
  {
    "path": "/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-entry-v2.py",
    "bytes": 18166,
    "sha256": "4f35289d7079fb6c0bd92e1a58e347d843f0c219524dbb1a0148fdcab6446e55"
  },
  {
    "path": "/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-replica32-backward-profile-resume-20261010-bottleneck-independent-readout-v1.json",
    "bytes": 54589,
    "sha256": "6847bb72f3bf57f09a06cce3caaba9c91780b8dbc29bf22f509862e929870fe3"
  }
]
```
