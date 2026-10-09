# Current large-SFT high-impact ranking

Current candidate takes **337.50 s per whole child**, including **251.45 s of measured updates**. Deleting every remaining nonloop second would conditionally give only **1.342×**; halving the complete measured loop would conditionally give **1.594×**. These are arithmetic scenarios with every other cost fixed, not proposed speedups or hardware bounds.

The next 1.5× whole-child target needs **112.50 s** saved, or **44.74%** of the loop if all other time is fixed (loop rate **1.810×**). The 2× target needs **168.75 s**, or **67.11%** of the loop (loop rate **3.041×**).

First measure current exposed gather/layout/preparation/activation-copy/compute costs across all ranks, preserving the exact row-only cached6 source composition. Then rank prefetch-aware packed ownership/residency, duplicate forward-gather removal and heterogeneous assignment by the critical-path seconds they can actually remove. Old individual kernel/counter totals are hints; they do not define the current removable fraction.

The old full 60 packed-owner screen was **-2.394% slower** despite reducing transport. Its backward entry performs synchronous gather on the compute stream, then layout/decode, and retains original dense local shards. Any replacement must preserve useful prefetch and stream overlap; do not rerun this older owner unchanged as a high-impact candidate.

The older rank 4 trace illustrates why counts need a dependency model: 2.934 s CPU layout and 10.025 s CPU prepare overlap only 0.217/0.326 s GPU-idle respectively. Its 9.463 s NCCL union is not wire utilization; coverage gates remain incomplete, and the old single profiled update is incompatible with the new current timing pair. No duration sum is promoted to a current bound.

Source reads confirm the native adapter bytes still match the actual qualified cached6 reader pin. The companion JSON binds exact current and older evidence and states all scope limits. No new experiment, profiler implementation, GPU/framework call, raw trace/model/archive read or source mutation was performed. Root owns the prepared full-six profile and admissions.
