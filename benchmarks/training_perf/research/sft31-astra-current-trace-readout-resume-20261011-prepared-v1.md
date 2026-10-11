Current trace reader prepared; actual profile attribution pending terminal evidence.

The reader is a bounded CPU-only streaming Chrome parser with one trace read and
SHA256 pass. It retains compact interval records, joins kernels to unique runtime
correlations and enclosing same-thread annotations, and reports phase-exclusive
GPU family combinations. CPU annotations, device interval unions and sums are
reported separately. Forward/backward gather, equality and synchronization scopes
are separated where labels permit. Runtime synchronization gaps and the largest
40 kernel names supplement the source-linked results. Ambiguous correlation is
explicitly unresolved; broad projection/MLP ranges include preparation, not just
GEMMs. Kernel-name-indicated reconstruction is a weaker attribution category.

CPU44, one thread, address-space limit3GiB, wall limit180s, actual trace<=256MiB,
output<1MiB. Source and compact evidence budget16MiB. No GPU, queue, lease, Torch,
model, optimizer or operand access. Root must send the terminal path and source,
six-rank completion, original batch and Adam1 evidence before actual trace access.

The synthetic selftest-v2.json passed interval-union/intersection, exclusive
overlap conservation, same-thread containment, unsigned64-bit correlation,
asynchronous completion outside CPU annotations, streaming schema and exact
single-pass digest checks. Actual trace reads remain zero.

Run with taskset -c44, CUDA_VISIBLE_DEVICES empty and OMP/OPENBLAS/MKL threads1,
using uv run --no-project python and reader-v1.py --trace <terminal-path>
--output <new-owned-result-path>. Root alone admits/dispatches GPU work.

No-tracked-GPU intervals are upper bounds on possibly removable exposed gaps,
not causal proof or guaranteed savings. A broad join can wait for useful work;
CPU wait duration and kernel time cannot be added. Reverse prefetch is worth
screening only if attributed current backward-gather/join exposure supports it.
Compare observed bounds against the required1.126170s/update, while retaining
that profile durations include overhead and one rank cannot establish six-rank
critical paths, physical bandwidth, performance MFU or equivalent-quality gains.
