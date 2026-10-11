# Six-rank complete-group 32768 preparation

This packet creates no GPU job, admission, lease, service or queue entry. The
worker/controller default paths do not import Torch or launch. Root alone may
create `native-operation-admitted-v2.json`, changing only the two dispatch flags
and adding the exact `root_admission` review/path/hash/fresh-attempt record.
`native-operation-queue-PREP-v2.json` remains intentionally invalid for dispatch.
An admitted queue job must pin PREP, admitted record and review using
`worker.queue_sources(plan)` and retain the queued ancestor lease witness.

The operation uses the existing original RawOwner/OwnerFixedBase, canonical
all60 packed GPU shards, direct raw NCCL gathers and four retired/reusable raw
slots. Original packed CT QW4/scales feed native Marlin forward; the input VJP
decodes that represented BF16 projection transiently on the same GPU. There is
no CPU activation offload, dense fullmodel mirror, prepared-weight replacement
or arithmetic edit to the original decoder. The public `ignored_params` seam
keeps original LoRA tensors replicated; materialization remains the original
loader. Fresh actual post-materialization tensor identities are checked.

Only layers56–59 execute. Input and incoming gradient are actual BF16
1x32768x5376 synthetic GPU tensors, positions0..32767 with original local/full
mask contracts. The complete-group autograd Function recomputes all four native
layers and calls genuine autograd.grad before raw retirement. Success requires
finite forward, finite input gradient and all14 original LoRA gradients, zero
outside-group gradients, eight group gathers and four attention VJPs per rank.
No optimizer or fullpolicy loss executes. This is not an original episode or
complete GRPO cycle.

The cheapest GPU check resolving this integration is **one** all-six run of
this last4 operation, default allocator22GiB/rank, worker150s, controller180s,
24 CPU threads and aggregate host RSS48GiB. All GPUs0–5 must be exclusively
root-leased; GPU6 is excluded. One rank or a shorter context cannot exercise
the actual six-rank gather/FSDP lifetime or32768 global-attention memory. Stop
at the first retained failure. No repeat or full60 run is warranted until that
failure is explained or this viability screen passes. Any longer watchdog or
memory limit needs a new reviewed packet rather than editing its admitted plan.

Attention uses the frozen `sft31-32k-context-resume-20261011-attention-candidate-v1.py`
and unchanged original worker's attention binding. Root reported certified
local gK/gV numerical failures for this candidate against retained inputs.
Consequently even a successful operation establishes memory/native-gradient
**existence** only; it cannot establish numerical correctness. Factory25 norm
rounding also differs from actual actor IR. No actor-native policy equivalence,
fullpolicy numerical/training-quality qualification or performance promotion
is claimed. Correcting the attention arithmetic requires a separate version,
source pins and focused numerical validation before qualification.

The CPU proof checks exact generated worker/controller source, all current
source pins, current checkpoint stat and its bounded266880-byte header (no
payload reads), dispatch-negative mutations, default-off executable paths,
unchanged attention/lease/admission ASTs and inherited complete-group lifecycle
tests. Six fake ranks return all220 slots for the full schedule; the last4
fixture returns14 slots with8 gathers. Fakes prove lifecycle ordering and
negative guards, not CUDA semantics or memory fit. The retained receipt is
`native-operation-CPU-proof-v2.json`; the proof ran on CPU45 under1GiB address
space and180s. Frozen candidate v1 files were not edited by this preparation.

The original SFT PREP pinned a different historical `fullmodel-v1.py` hash in
its old CPU receipt. This preparation explicitly pins its **current** source
and reruns its CPU proof; it makes no historical source-identity claim.
Root must keep these imports stable during any admitted worker lifetime.
