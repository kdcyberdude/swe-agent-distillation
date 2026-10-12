# Independent Unsloth GRPO reference source review

PASS for source review; fresh root admission remains required. All23 PREP pins match (1,584,265 bytes). Worker78e829… and controller e5eeacf… preserve the original100-step E2B/default4096/rank32 matrix task, reward functions, optimizer schedule and sampling. Selected-cell AST matches retained functional2 after exactly two model/output transport-path substitutions; text processor AST is identical. The reference is separate from32K/native SWE workloads.

Standard final FP32 PEFT adapter plus optimizer/RNG has actual payload-size guards under512MiB; initial control retains exact tensor hashes/RNG instead of duplicate248MB weights. Runtime serializer fit remains unknown. Fixed heldout values now seed NumPy inside saved/restored RNG scope; actual installed Unsloth training mode restoration was reviewed. Two tiny heldout checks cannot establish convergence.

Original loss/sampler/optimizer calls remain intact. First positive-LR/nonzero-signal and terminal parameter/gradient audits are measured;98 intermediate deltas remain unknown. Host timings include declared observations; nested phases cannot be added and output slots are not useful-token counts. MFU and bandwidth remain unknown.

Controller joins launch/PID/AP/source/UUID metadata to all7 inherited reservations before creating an isolated consumer. Fresh root owner/lease checks remain essential. New512MiB outputs persist on the host beyond keeper expiry; only the owned consumer is removed. Original expired keeper is untouched. Shared environment has hard12GiB tmpfs; controller does not independently enforce the declared1GiB new compile-cache allowance.

No framework/GPU/Docker/model or tensor payload/authority/queue/Git operation occurred in this review. The JSON records exact pins, routes, retained proof limits and runtime unknowns.
