# P2P maintenance readiness addendum

This additive note updates the earlier offline exact595 candidate proposal. No driver, module, kernel argument, firmware, BIOS, package, GPU workload, or service was changed for this note.

## Observed on this host

ROOT's saved `p2p_driver_isolated_ROOT_signing_IOMMU_clients_observation_v1.json` (SHA256 `3c7949f558fb1a9799ecb565fb0ec4026b4e6792268ab80f522d1f463feab166`) records Secure Boot disabled, lockdown `none`, signature enforcement `N`, and modules disabled `0`. Signature enforcement therefore is not an observed blocker for the offline unsigned candidate under the saved boot state.

All seven NVIDIA GPU IOMMU group types are `DMA-FQ`, indicating translated domains rather than identity domains. The saved client inventory includes the display/X process and unrelated GPU6 processes 8065 and 670937. These observations supersede the earlier pending signing and IOMMU checks; they do not establish ACS settings.

The empirical stock run remains valid: all three selected pair classes lack direct CUDA peer access, each simpleP2P correctness test was waived, and both six-rank NCCL controls passed using SHM connections. No patched-driver runtime result exists.

## Primary-source constraint

NVIDIA's CUDA guide states Linux bare-metal PCIe peer memory transfer is unsupported with IOMMU enabled and requires disabling it to prevent silent device memory corruption. It separately identifies ACS redirection through the CPU root complex as a possible performance cost. [CUDA multi-GPU systems, section 3.4.2.5](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html#host-iommu-hardware-pci-access-control-services-and-vms)

NCCL's current GPU troubleshooting guide likewise says a positive P2P topology result does not establish system correctness in translated IOMMU mode. It advises disabling translation for the affected GPU path and comparing P2P transport against a disabled control. [NCCL GPU troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html#linux-bare-metal-iommu-and-pcie-peer-to-peer)

## Concrete maintenance scope still pending approval

Do not load or test the patched driver under the recorded translated domains. A qualifying experiment requires an approved host maintenance window covering display/X, every GPU client, the unrelated GPU6 workloads, and the boot configuration needed to establish an appropriate GPU IOMMU mode. Kernel flags alone would not prove the effective mode; ROOT must verify it after the approved boot change. ACS remains a separate read-only prerequisite check. No generic ACS override or bridge write is part of this proposal.

Before any approved boot change, preserve the exact current boot configuration and rollback route. Run a fresh stock control in the newly qualified system mode, then the pinned P2P-only595 candidate, then restored stock in the same mode. This separates a possible IOMMU configuration effect from the driver patch effect. Keep the same bounded pair samples, correctness criteria, six-rank NCCL default/disabled commands, GPUs, and environment. A resumed original project workload is required to claim project benefit.

The offline source/build and copied signed stock module rollback set remain the concrete candidate prepared in the earlier proposal. A successful build establishes build readiness only. No maintenance approval has been given, and no runtime patch, reboot, stop, or boot configuration change has been performed.
