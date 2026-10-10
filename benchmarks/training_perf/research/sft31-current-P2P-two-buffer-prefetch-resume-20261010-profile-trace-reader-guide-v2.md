# P2P profile trace reader V2 — held corrected pass

This immutable successor is source-qualified only. V1's actual SIGALRM timeout remains a failed execution with unknown raw EOF, attribution completion and overlap. V2 has not opened the actual trace. Root must authorize a distinct corrected raw pass; this packet authorizes neither training nor a GPU job.

Reader: `profile-trace-reader-v2.py`, 18,552 bytes, SHA256 `48bd831a37f0940c5224ab3c14640231545c7e16430c59619cecc6fce6b80235`.
Focused proof: `profile-trace-reader-proof-v2.json`, 2,366 bytes, SHA256 `b6a7cbeb73664658c6d7f40945c8fcd4a8ca08760dbe0bec18db6dc1284388a4`.

The source retains V1 through seven uniquely checked loader seams, fifteen effective-template seams and twenty parser seams (thirteen retained plus seven new). Complete compute/NCCL/copy lists are unioned once; immutable prefix-coverage indexes answer both recover-group and P2P issue queries. Indexes are constructed after final list construction, with no identity cache. Same-thread/correlation, unknown attribution, complete-phase, source, clock, C0, PID, count and raw descriptor gates remain. The C streaming parser preserves arbitrary-size integer identifiers.

The actual rewritten group helper executed 118 synthetic queries using one full-compute index construction, compared with 118 original full-compute merges. Nine interval cases cover empty, disjoint, touching, overlapping, nested, zero, signed, fractional and large-offset coordinates. All query differences were zero against the predeclared absolute allowance of 1e-8 seconds. The actual indexed P2P fixture also exercised ambiguity and count rejection. These are operation-count and semantic checks, not actual speed measurements. The focused proof took 0.026104829 seconds on CPU45 and made zero actual trace reads, framework imports, GPU calls or frozen-main calls; prior broad proofs were not replayed.

The append-only `OUTPUT.progress.jsonl` journal records bounded phases and raw byte milestones (16 MiB spacing): at most 256 records / 256 KiB, each record at most 1 KiB. Raw EOF with digest/descriptor verification is recorded separately from completed attribution. The retained `completed` flag is set only after complete attribution. A caught 280-second soft deadline leaves a nominal 20-second export margin under the 300-second hard deadline. Both successful attribution and caught failures switch to the remaining hard alarm before report serialization. If a long native call prevents timely signal delivery or the hard deadline terminates export, the journal may be the only retained progress; no completion may be inferred from it.

Actual cost remains CPU44, one math thread, empty CUDA visibility, 4 GiB address space, 300 seconds total, one trace at most 1 GiB, source/metadata at most 32 MiB, companion/report each at most 8 MiB. Inherited insertion caps remain: GPU/runtime events 1,000,000 each, annotations 1,250,000, raw events 10,000,000, labels 16,384, process metadata 65,536, names 10,000, parents 64. The unchanged categories and rank2-only observation limit cannot establish wire bandwidth, another rank's critical path, controlled speedup, learner quality or sustained MFU.

Root review must retain all V1 fields and exact new `cost`, reader/dependency pins, actual C0/source-closure/companion/boot bindings and a null upfront trace SHA256. Add `new_raw_cost_decision` as an exact `{path,bytes,sha256}` reference. Its decoded decision must set `authorize_corrected_raw_pass: true`, reproduce the exact new cost and pin `previous_timeout` to `profile-trace-timeout-decision-v1.json` (2,736 bytes, SHA256 `29ed4f148ea1241eff07449e28bbaab38c10aa0cb4992105e959d8be6f8e61e1`). No raw prehash or source/archive rerun belongs in this reader.

Held execution command after root's distinct admission:

```sh
taskset -c 44 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 IJSON_BACKEND=yajl2_c /usr/bin/python3 /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-P2P-two-buffer-prefetch-resume-20261010-profile-trace-reader-v2.py --run --root-review ROOT_NEW_REVIEW --output /home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/sft31-current-P2P-two-buffer-prefetch-resume-20261010-profile-trace-readout-v2.json
```

Retain any failure and phase journal. Numerical/training-quality/performance/sustained/hardware-limit qualification remains held regardless of parser exit status.
