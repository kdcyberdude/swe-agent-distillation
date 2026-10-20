# Actual q3 decode operands

The closed375-response model witnesses fail token equality on both architectures;
they remain failed. Earlier operation checks use controlled-retrieval prefill
operands adapted to decode geometries. Capture actual decode operands before
attributing the model difference or making a new serving proposal.

Follow the [predeclared diagnostic](../MTP2_M32_query3_v502_cache/ACTUAL_INPUT_DIAGNOSTIC.md).
One original128-token warm request and120greedy17-token diagnostic requests run
in the unchanged native MTP2/QAT/BF16/V2/uni/async/eager engine with32K ceiling,
APC/P8192/max sequences128/memory.65. Ignore-EOS is diagnostic only. The first
selected q3/global512/8Q/1KV/context120call retains actual Q, full paged K/V,
query offsets, block table, valid lengths, scalars and native enum metadata.
Inputs are saved before replay so a replay failure preserves their bytes.

The exact native and qualified q3 helpers run on these identical live operands
with separate outputs. Preserve the original candidate return/output. Require
full finite outputs, own eager/graph words and live candidate/eager words.
Unused physical cache slots are retained bytes, not valid KV/finiteness inputs.
Limit exported input tensor bytes to4GiBper card. No captured tensor is committed
to Git; metadata, output hashes, source snapshots, calls and all failures are.

Each GPU0orGPU2 diagnostic uses4CPU/24GiBqueue/22GiBDocker, existing24GiB GPU cap,
380s child+20s scoped cleanup/420s whole. GPU6 is excluded. Queue/live owners
take precedence. Raw outputs/caches stay onAlex. No performance or quality
claim follows; extra native/q3/graph calls and capture waits are diagnostic.

Independent GPU-hidden CPU1/8GiB/300s closure samples fixed contexts0,39,79,119,
all their actual query positions, every head/output coordinate and every valid
KV position. Preserve original FP64/representation-aware budgets, RMS/excess
outliers and candidate/native limit; do not change a threshold or choose cases
based on errors. Verify all raw hashes and source/runtime/accounting guards.
The failed token witness remains failed even if these samples pass. This does
not qualify benchmark scores, full model/graph behavior, sustained MFU or
equivalent-quality job cost.
