The global grouped-KV candidate completed two retained forward/backward operations
on each of physicalGPU3/4090 andGPU0/5090. All eight declared BF16 precision
screens and exact-repeat diagnostics pass, including every declared zero row.
Both queue receipts exit0 without timeout. Root joins actual commands, UUIDs,
workspace, source archives, dtype/count ledgers, resource caps and cleanup in
`sft31-current-attention-centered-BF16-batched-KV-global-resume-20261010-readout-actual-v1.json`
(SHA256 `837ec04a91314cb847a43038a13855f1bc2137255b5ca3a62ef61f1ef2cee954`).

Each card actually executes112 BF16-input/FP32-output `mm` and64 `bmm` calls
over the two operations. Peak allocator is2,021,960,192B onGPU3 and
2,021,961,216B onGPU0; final owned allocator is0. Five flags restore, the
pre-CUDA workspace stays `:4096:8`, and secondary cleanup errors are empty.

The second, profiled backward GPU union is21.752ms on4090 and11.897ms on5090.
Earlier unbatched centered diagnostics were20.007ms and12.373ms respectively.
These separate diagnostic runs do not establish a controlled gain. Fewer matrix
launches have not shown a clear win across both card types; retain the candidate
as an operation-screen pass and keep the first learner integration unbatched.
Do not spend a longer training evaluation on this batching change yet.

Root reads5,411,187B of explicit small metadata/current and archived sources
once, with no raw traces, tensor payloads, framework imports or GPU calls.
Numerical evidence covers this retained global operation only. Full-model
numerical accuracy, pilot/broader quality, controlled training speed and the
25%-MFU/600s target remain unqualified. No operation timing creates a model-MFU
point or a hardware-limit claim.
