# Tiled CUDA candidate v6: runtime dependencies and writer route

The separate frozen 17-source package defines its own output writer before binding the unchanged numerical routine to the merged original/new globals. This corrects kernel4's missing numerical globals and kernel5's captured old output writer. Neither rejected candidate was admitted. The original kernel2 failed CUDA gradient attempt remains preserved.

Five focused CPU controls pass on their first run in 1.882 seconds, and the exact worker dry run passes. Coverage includes source/precision/parent rejection, actual unit helpers with synthetic process records, the actual numerical routine through setup before a deliberate first tensor allocation stop, and the actual create-only writer in a temporary directory. CPU fixtures used no CUDA allocation, real unit or lease. The predecessors' failed fixtures and intermediate snapshots remain.

[Machine record](gemma_tiled_kernel_probe_v6_cpu_candidate.json) binds the complete source map, candidate/control and raw results. Independent prelaunch review is pending. The FP32 attention work uses BF16 inputs and outputs; the original native BF16 reference, cases, seeds, numerical gates and efficient dispatch requirements are unchanged. No model, optimizer or full-context qualification follows from these tests.
