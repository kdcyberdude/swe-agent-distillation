# Proposed system-disk placement for one bounded inference screen

This is prepared and **not authorized or enqueued**. The proposed persistent
runtime is
`/home/kd/Desktop/proj/gemma_swe/benchmarks/official_adk/results/e2b_qat_root_scratch_v423/prepared`.
Its `runs/` directory would contain the private ADK workspaces, generated
caches, logs and hardware capture during this one screen. The existing
`results/` ignore rule excludes this directory. It has not been created.

The [exact proposal](proposal.json) records602.81GiB free on the system
filesystem and53.86GiB on `/alex`. The226approved cache deletions reclaimed
35.95GiB, but cannot admit the original64GiB guard. The56previously excluded
generated cache directories total just0.027GiB. No additional deletion is
proposed by this alternative.

User approval must explicitly override the root AGENTS.md instruction:
“Store generated training/evaluation outputs, checkpoints, traces, and per-run
caches on `/alex/gemma_swe_artifacts/`.” The override is limited to this run's
runtime directory. Model/data inputs, the dedicated compiler and private pip
seeds, the byte-exact initial14K adaptive state and the frozen preparation
bundle remain on `/alex`. All attempts and workspaces are preserved. Permanent
metrics/traces are to be copied back to the proposal's explicit `/alex`
retention directory, and inference evidence retained in Git as usual.

The [spec](run_spec.json) preserves V402's model/actor/observer policies and
480second warmup/120second measurement. Resources remain26CPUs,200GiB Docker/
208GiB queue RAM, exclusive GPUs0–5 and1800seconds total. It uses fresh port21423,
state and record namespaces. All33prepared-source hashes match V402 except
`run-config.json`; restoring only its port and state path exactly restores the
original configuration. The original native64GiB startup and16GiB runtime
checks already measure the actual run directory, so neither source nor
threshold changes. The queue manifest binds693source/receipt files.

The failed first preparation is retained in
`../scratch_placement_v422/preparation_failure.json`. It stopped before bundle
or runtime creation because the V402 queue pinned the status README that the
completed cleanup report updated. V423 explicitly refreshes that one metadata
pin; all imported/prepared source pins remain unchanged.

Physical storage placement can change setup and I/O timing, so a result cannot
isolate the bootstrap speedup. This remains a short screen, not600second or
quality qualification. The full functional comparison is inconclusive and the
>50%MFU/zero-loss goal remains unachieved. After any approval, materialization,
queue admission and independent metric closure must verify the actual paths
and retained bytes. There is no automatic cleanup or promotion.

The success-only [independent closure](closure_job_v424.json) is now prepared
and unqueued. Exact inverse proofs preserve the prior whole-window and per-GPU
audits. Added checks verify the actual runtime filesystem, unchanged disk-guard
source and a complete byte-verified copy of every hardware-manifest artifact
to `/alex`. The six [CPU fixture cases](hardware_copy_CPU_v424.json) execute the
actual derived archive helper: full copy/index/private-inode/source-isolation
checks pass, while missing, corrupted, out-of-scope, symlink and preexisting
destinations reject before writes. All fixtures remain on `/alex`. An initial
relative/absolute source-pin binding error is retained; the corrected closure
binds732pins. These CPU gates establish no actual runtime archive, GPU result,
quality or sustained MFU qualification.
