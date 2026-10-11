The V3 activity filter appears effective; the failed export does not indicate an
obvious fallback to full ATen CPU tracing. This conclusion is limited to the
authorized2MiB prefix and installed source inspection.

Exactly2,097,152 bytes were read once from the incomplete rank5 temporary trace;
no full trace parse/hash was performed. The stable before/after identity was
device66307, inode68832499, size268,435,456, mtime_ns1791685808622620237. The prefix
SHA256 and category counts are retained in incomplete-v3-prefix-v1.json.

The prefix contains6509 complete events:5153 user annotations,377 CUDA runtime,
221 kernels,26 CUDA driver,13 GPU copies,5 CUDA synchronization,642 ac2g flow,
71 metadata and1 overhead. There are zero cpu_op events. User annotations include
120 attention forwards,60 attention VJPs,598 represented-input equality checks,
241 device synchronizations and118 raw all-gathers. These are prefix event counts,
not exclusive timings or a complete-profile certification. Category ordering can
place user annotations ahead of other activity; absence in the prefix alone is
not proof of absence throughout the uninspected suffix.

The221 kernel events already consume290,062 serialized characters, largely from
long demangled C++ kernel names. The prefix contains legitimate CUDA kernel,
runtime and flow records, so omitting CPU_OP does not imply a small Chrome JSON.
No complete-size estimate is justified by this category-blocked prefix.

Installed torch/profiler/profiler.py preserves mixed activity dictionaries in
_parse_activities and forwards activity_filters to autograd.profile. Installed
torch/autograd/profiler.py forwards the filter to _prepare_profiler. The observer
source SHA25686265646009bc0ba0132cf392ab7d01d84a5f1cdd1025dc469f29846556b16d0
matches the V3 preparation binding. No Torch import or GPU operation was used.

The launcher logged repetition1 on all six ranks (5.7357–5.7425s, instrumented),
then profiler_stop at08:00:05 and export failure at08:00:08. The file reached the
exact256MiB cap. Child termination followed at08:01:13, and the root receipt
records exit1 at111.292s. Thus the observed sequence is cap-hit/export failure,
then the enclosing child deadline, rather than a missing productive step. These
logs do not replace a successful six-rank terminal validation/complete trace.

Decision: retain the intended filter and correct bounded export handling/cap
under a fresh root admission, or choose an explicitly reduced capture scope.
Changing profiler filtering blindly is unsupported. A larger bound must still
fail cleanly on cap/error and remain compatible with readout CPU/RAM/time budgets;
no guarantee is made that any particular larger bound will suffice. Disabling
correlation or required runtime events would undermine the intended attribution.
No candidate speedup, exposed-wait duration, MFU or bandwidth can be concluded.
