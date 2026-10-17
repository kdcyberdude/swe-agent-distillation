# Complete model build with the same-tree attention header

The new private runtime66 copies sealed runtime33 byte-for-byte except the
V65 attention header. Its extension/registrar and graph remain unchanged.
Recompile the retained V54 complete20167-task CUDA worker against the new header
for SM89 and SM120 with the unchanged precise builder. This is a CPU-only
resource proof, never executable model bindings. The original full graph and
old build evidence are reused; code generation and numerical gates are not
relabelled as new evidence. V65 operation closure and actual live-model checks
remain mandatory before any model/performance claim.

Bounds: pinned image,1CPU at core30,8GiB RAM,240seconds,no network,no GPU.
Retain source manifests, old generated-source hashes, flags, dependencies,
compiler output and full worker resource/spill reports. No GPU successor is
automatically admitted by this CPU build.
