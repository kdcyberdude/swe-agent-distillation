# Projection transport source investigation

The measured V319 named-kernel sum attributes41–50% to Marlin projections.
The [Emmy source](https://github.com/cloudrift-ai/emmy/tree/c7565d0c2f42cc3288a30023e0af9c1a66826337)
is pinned to `c7565d0c2f42cc3288a30023e0af9c1a66826337`. Nine small files
(132KB), including its Apache license, are retained with byte hashes.
No compiler is installed, imported or executed.

The static audit finds a BF16×BF16→FP32 MMA atom and a separate TMA staging
choice. An upstream SM120 fixture combines them, but enables fast math;
it is not numerical or performance evidence for this checkpoint. The FP16
partial-accumulation path changes arithmetic and is not selected. Any proposed
operation must explicitly preserve BF16 and FP32 accumulation.

The next feasibility question is whether TMA can stage original Marlin
packed codes/scales without changing group32 signed-int4 dequantization,
layout or MMA order. No adapter, compilation, numerical pass, graph integration
or speedup is established. Other-model benchmark gains do not transfer here.
Retain the existing FP64 gates and quality criterion before any GPU probe.

The subsequent [V380–V389 bulk-copy screen](../marlin_bulk_v380/README.md)
preserves arithmetic and passes all GPU/independent FP64 checks, but is slower
than its matched compiled control. That implementation is rejected; this source
review remains a historical eligibility receipt.
