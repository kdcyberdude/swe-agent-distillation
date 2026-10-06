# Exact 595 P2P candidate: offline build and maintenance proposal

## Prepared and verified

The exact P2P-only commit `08b4e9b50253652a4beb784215fc045248d2eb1d` has sole stock parent `db0c4e65c8e34c678d745ddb1317f53f90d1072b`. Its 3,810 source files are unchanged. It includes neither the later hugepage host-registration change nor a 615 driver/library patch. [Pinned patch](https://github.com/aikitoria/open-gpu-kernel-modules/commit/08b4e9b50253652a4beb784215fc045248d2eb1d).

All five modules built offline for `6.8.0-51-generic`, version `595.58.03`, with at most four CPU jobs and four CPUs in their affinity. Successful elapsed time was 44.51 seconds. The first attempt failed at the stock link rule because inherited `LDFLAGS` contained `-Wl,--no-as-needed`; identical official stock link rules were compared before the successor invocation added only `LDFLAGS=`. Both attempts and full logs remain saved. There was no driver-source edit, install, GPU query, module operation or boot change.

Five isolated copies of the installed signed stock modules are staged and hashed for rollback (11,646,804 bytes total). Their installed paths remain unchanged. Candidate modules are unsigned. The complete packet pins the archive, source manifest, both build sources/receipts/logs, module bytes and stock copies: [offline readiness packet](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/p2p_driver_isolated_exact595_offline_candidate_and_rollback_readiness_v1.json) (SHA256 `757a3c48baf88b1abb57d847da922ce6cb3220631af63b33dae8f71d78970aeb`).

## Remaining load prerequisites

The build retained the GCC 13.2 versus kernel-header GCC 13.3 warning; the saved working stock NVRM banner also identifies GCC 13.2. The compiler check was not bypassed. BTF generation was skipped because local `vmlinux` is absent, and six missing-prototype warnings were retained. Build success establishes compilation only. NVIDIA documents a matching kernel-interface toolchain and matching 595 firmware/user components. [Official 595 source requirements](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/db0c4e65c8e34c678d745ddb1317f53f90d1072b/README.md).

Before loading, ROOT should resolve actual signing enforcement and an existing enrolled signing route, actual IOMMU domain/ACS/bridge routing, and all NVIDIA device clients. No private signing key was read, no signing/enrollment was attempted, and no BIOS or IOMMU change was made. Unsigned candidates cannot be assumed loadable. Same-generation behavior is untested; mixed 5090/4090 remains unqualified for this 595 candidate.

## Concrete proposed maintenance action

The preferred first test is a **transient replacement of the shared NVIDIA modules**, with installed stock files and matching firmware/libraries preserved. This requires explicit approval covering every NVIDIA client, including the unrelated GPU 6 owner and display clients. It cannot be confined to the six project GPUs while a different owner continues using the same driver.

1. Owners finish or save their GPU work and release all NVIDIA clients. Keep an independent control session available. ROOT verifies that each client is released; this preparation does not authorize stopping those clients.
2. Resolve signing before any driver operation. Bind the exact approved candidate/signature hashes. Naturally unload the existing dependent modules and core; never force an unload. If the shared modules cannot be unloaded, retain stock and stop this attempt. A reboot, persistent installation, key enrollment or settings change needs its own explicit approval.
3. Load the staged same-version modules in dependency order. Verify version, vermagic and the actual loaded `nvidia`/`nvidia-uvm` srcversion or ELF build-id against candidate metadata. The 595 version string alone cannot distinguish stock from this patch.
4. Run the unchanged child commands for the owned pair and six-rank default/disabled NCCL controls within their 120-second bound. A future ROOT admission must bind the loaded candidate identity; the prepared stock parent intentionally rejects any different driver build. Preserve failures, timeouts and waived correctness. Record actual peer capability, transport, correctness, bandwidth/latency and loaded identity.
5. Naturally unload the candidate, restore the exact signed stock artifacts in memory, verify loaded stock identity, and repeat the smallest discriminating stock control before owners resume. Verify recovery for the unrelated GPU 6 owner as part of the approved maintenance scope.

Any failure to establish correct direct transfers ends the patch qualification. If correct transfers improve repeatedly, the next experiment is the original matched project workload with unchanged numerical/gradient/update/export/fresh-resume gates and full elapsed timing. The stock measurements already show both NCCL arms selecting SHM, but establish no patched-driver benefit. [Actual stock readout](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/p2p_driver_isolated_actual_stock_empirical_readout_v1.md).

**Pending:** signing/IOMMU/client prerequisites, approved shared-driver maintenance, actual patch loading, patch transfer correctness, rollback control and matched project benefit. No runtime driver action is authorized or performed by this investigator.
