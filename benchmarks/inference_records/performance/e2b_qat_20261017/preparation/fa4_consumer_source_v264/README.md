# Static FlashAttention consumer-GPU review

The four upstream source files are pinned to commit
`965c9212e6be33c821ee9f2b461564c5c91a2503`, with byte hashes in
[the receipt](receipt.json). This is source review only; no package is
installed or imported and no GPU/model operation runs.

The [SM120 implementation](https://github.com/Dao-AILab/flash-attention/blob/965c9212e6be33c821ee9f2b461564c5c91a2503/flash_attn/cute/flash_fwd_sm120.py)
uses SM80 MMA with a documented99KiB shared-memory budget.
The [dispatch](https://github.com/Dao-AILab/flash-attention/blob/965c9212e6be33c821ee9f2b461564c5c91a2503/flash_attn/cute/interface.py)
rejects paged KV for SM120 and selects128x64 tiles for head sizes above64.
The [CPU check](eligibility_CPU.json) evaluates only the inspected arithmetic
predicate, using a99KiB capacity stub:

| Head size | Q/KV tile | Required shared memory | Predicate |
| --- | --- | ---: | --- |
| 128 | 128x64 default | 64KiB | passes |
| 256 | 128x64 default | 128KiB | fails |
| 512 | 128x64 default | 256KiB | fails |
| 256 | 64x32 explicit | 64KiB | passes |
| 512 | 64x16 explicit | 96KiB | passes |

Keep the current paged Triton runtime. Smaller contiguous-only tiles remain
possible operation experiments if profiling justifies them; predicate success
does not prove compilation, occupancy, numerical accuracy, gather cost, speed
or ADK MFU. The earlier FlashInfer FA2 rejection is a different implementation.

The first reader incorrectly walked an SM80 `elif` while counting SM120
defaults. Its [source](audit_initial.py) and [failure](failed_attempt.json)
remain intact. The corrected reader restricts traversal to the SM120 body;
all five arithmetic cases and the paged-cache guard then pass their expected
static checks. No serving or precision policy changes.
