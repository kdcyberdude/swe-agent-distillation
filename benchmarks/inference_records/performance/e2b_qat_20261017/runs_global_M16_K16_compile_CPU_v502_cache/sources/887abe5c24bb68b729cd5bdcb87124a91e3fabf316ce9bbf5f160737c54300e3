# Offline M16/K16 full-value attention hypothesis

The current graph-node capture identifies attention as 34–49% of summed named
kernel duration, with a common 100,608-byte shared reservation and 255 registers
per thread. This is a measured resource reservation, not achieved occupancy or
recoverable wall time. Both M64/K16 candidates are already slower than M32 and
remain rejected.

Consider exactly one different binding: M16/K16, all 512 value columns, four
warps and one stage. Its smaller query and key tiles may permit two blocks per
SM, but the compiler must establish actual shared/register requirements first.
More tiles also repeat KV loading and online softmax work, so memory fit does
not predict a speedup. The complete native kernel AST, represented BF16 operands,
FP32 accumulation, masks, paging and normalization remain unchanged; changing
key tiling still changes reduction grouping and requires the original FP64
gates if a later operation screen is justified.

Prepare one device-hidden compile for explicit SM89 and SM120, with the
unchanged qualified M32 control. CPU1/10GiB queue/240s whole;
read-only, network-disabled runc container CPU1/8GiB/180s plus 15s owned cleanup.
No CUDA sensing, GPU devices, loaded cubin, weights or acting model. Preserve
the existing four admission/cleanup regressions and prove exact source
inversions. Compiled register/shared reservations can bound possible block
residency but do not measure it. No automatic parameter sweep, GPU successor,
model integration, changed quality tolerance or MFU/power/bandwidth claim.
