# Narrow BF16 softmax + AV packing screen

Held for root review; preparation has not compiled or dispatched GPU work.

The candidate writes the exact original packed FP32 probabilities and halo BF16 probabilities/values in the existing row softmax kernel. It preserves the original full-row max/sum algorithm, BF16 rounding, QK and AV GEMMs, and inherited backward. At T7593 it removes 70,310,912 logical bytes of unused BF16 writes and 135,478,560 logical bytes of FP32 rereads, with two launches becoming one. These are requested tensor bytes, not measured DRAM savings or a training speedup. Added copying inside a 1024-thread block could slow the row kernel; the screen decides.

The retained native.safetensors reference was recomputed for isolated attention using the represented Q/K/V and incoming gradient. It includes output and all input Q/K/V gradients; captured full-model KV gradients are not substituted. Exactness is a targeted unchanged-arithmetic regression. Numerical component success does not qualify pilot/broader training quality.

1. Review the frozen candidate and v2 CPU source/address proof. It passed all 14,958 halo layout cases and 66 value partitions on CPU46 in 2.43 seconds, 22.3 MiB peak RSS. No framework imports or GPU calls.
2. Fresh-check all compact source hashes; bind both retained large payload hashes once (stream, not duplicate worker rehash), their declared stats, metadata SHA and source/receipt joins. Use ownership and lease evidence, not GPU utilization, to admit GPU4. GPU6 stays excluded. Check combined host/PCIe/storage allocation against any current controlled comparison.
3. Create the NEW root admitted-plan at the manifest-declared path. Required JSON fields: `worker_sha256`, `prespec_sha256`, `gpu_uuid`, `one_shot: true`, and `retained_payload_sha256` exactly matching the prespec. Include root review, lease, fresh hash evidence and resource receipt in additional fields. Add that AP path/hash to a NEW admitted manifest source_sha256 before enqueueing. The held manifest itself must not be enqueued.
4. Admit one diagnostic on physical GPU4 UUID GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c, 10 GiB GPU cap, 2 CPU allocation / math1 / MAX_JOBS1, 8 GiB combined process RAM, 240-second controller process-tree limit. No competing controlled full-six comparison. Clear any inherited TORCH_CUDA_ARCH_LIST that conflicts with 8.9; compilation targets only SM89. Compiler phase alarm 150 seconds; warmed screen alarm 60 seconds. The queue must retain stdout/stderr, terminal/resource receipt and result including failures and stop any compiler child left by a phase failure.
5. First prove exact finite p32, halo probability and repeated V values versus current operation. Then check current and fused isolated output plus all Q/K/V input VJPs against the retained native. Stop first discrepancy before timing. Two reversed-order warmups and up to eight suboperation pairs follow. If median candidate/control stream-time ratio is <=0.99, time up to four isolated forward+QKV-VJP pairs. Stop a comparison after two consecutive pairs at least 10% slower. Record CUDA stream elapsed and CPU wall separately; neither includes data preparation, compilation, optimizer, full model/job or time to quality.
6. Retain rejection or provisional component gain. Root decides any further independent screen and later matched SFT validation; no auto-promotion or claimed whole-job gain.

Paths:
- CUDA: `/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b_av_softmax_pack_fusion_resume_20261009_v1.cu`
- Adapter: `/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b_av_softmax_pack_fusion_resume_20261009_v1.py`
- Worker: `/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b_av_softmax_pack_fusion_screen_resume_20261009_v1.py`
- Proof implementation: `/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b_av_softmax_pack_fusion_proof_resume_20261009_v1.py`
- CPU proof: `/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-av-softmax-pack-fusion-sourceproof-resume-20261009-v2.json`
- Prespec: `/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-av-softmax-pack-fusion-prespec-resume-20261009-v2.json`
- Held manifest: `/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-av-softmax-pack-fusion-held-manifest-resume-20261009-v2.json`
- Fixture: `/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/e2b_six_window_dp_4090_8k_steady_gpu4_v1_r12/rank4-components/attention-cases/local.safetensors`
- Isolated native output/VJPs: `/home/kd/Desktop/proj/gemma_swe/benchmarks/results/training_perf/e2b_ncu_attention_window_av_gpu4_v2/native.safetensors`

Binding correction: v2 uses root's single fresh streamed payload check and the exact original retained counter evidence key for native.safetensors. Correct SHA: `523ceac9eedfba108170d60408a000715850407b777fac5c8357c9a14876127b`. Root verification receipt: `/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research/e2b-av-softmax-pack-fusion-root-payload-check-resume-20261009-v1.json`. Preparation did not reread/hash the payload. All candidate sources and source/address proof are unchanged. Root AP path is v2 as declared by the held manifest.
