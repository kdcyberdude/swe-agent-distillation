# Native host tensor-metadata validation

The full model still inspects512 bound tensors through thousands of Python
calls each token. This CPU-only extension snapshots the same storage pointer,
capacity, tensor pointer, offset, sizes, strides, precision and device fields,
then checks every field on every call in C++. It checks the current Python
dictionary, so replacement/removal of a tensor is detected. Retained original
Tensor references protect the snapshot's storage lifetime. No tensor contents,
CUDA runtime calls, kernels or model construction occur in this helper.

A future bridge may install this only after its existing full CUDA/shape/
capacity/alias validation. Equality to validated metadata preserves that alias
invariant without rescanning unchanged intervals. CPU tests reject resized,
restrided/rebound/replaced tensors, changed mapping keys and changed position;
an alias with identical metadata remains valid. This does not relax ownership,
stream, request-state, token, position, cancellation or export-lease checks.

CPU image build/test is bounded to1core30,8GiB,120seconds,no network/no GPU.
A512-tensor CPU microbenchmark is diagnostic only; actual GPU-model host/step
performance requires a separate source-pinned queue run. No model or600s claim.
