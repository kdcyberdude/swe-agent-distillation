# Native fast-prefill dependency investigation

Later bounded model work is recorded in the
[V364–V376 compatibility/timing investigation](../fast_prefill_model_v364/README.md).
V366 corrects the private exception for the assistant's actual native HF
normalization and draft-config derivation. CPU367 and CPU370 pass actual-image
imports and forwarding fixtures. V368's two retained failures identify a
nullable-metadata observer error; V371 passes with only its one-line fix.
V374/V376 then establish matched small-eager cold-group wall gains of13–15%
on5090 and24–35% on4090, without new MFU or task-quality qualification.
The initial V359 overlay below remains an unmounted historical receipt.

The [upstream Gemma4 implementation](https://github.com/vllm-project/vllm/pull/38879)
skips prefix rows in trailing KV-sharing layers. That is a larger mechanism
than the selected q5 tile. Its E4B/B200 measurements do not establish E2B QAT
accuracy, speed or MFU on this workstation.

A bounded1CPU/128MiB read-only, network-disabled, GPU-hidden container captures
ten sources from the exact installed image. All match the host0.30.0 commit
`ced6857afa0ea7b2e3f0846a62e1394e90f15607`; native Gemma4Speculator matches its
original witness SHA.16executed native guard fixtures confirm that
`SpeculativeConfig.use_eagle()` includes MTP, so native configuration rejects
MTP+fast-prefill. No installed source is modified.

The actual V2 Gemma4 draft uses Q-only attention against target K/V and samples
terminal hidden states. This motivates a narrowly scoped compatibility
hypothesis. Source-formula enumeration covers260terminal positions, but is
not execution of the Triton indexing kernel.

V358 executes the exact pinned native`FastPrefillHelper`, metadata class and
`Gemma4Model.fast_prefill_forward` bodies on CPU tensors. Six cases cover a
long chunk, mixed prefill/verification, ragged batches, stale padding, all
rejected-tail terminal positions and FULL/microbatch bypasses. All344terminal
row checks pass, and the original batch descriptor is restored. Decoder
arithmetic and metadata/graph wrapping are fixtures. These checks do not prove
native model arithmetic, backend composition, numerical correctness or quality.
Skipped full hidden rows intentionally differ; a global EAGLE bypass would
therefore be unjustified.

V359 prepares a private, unmounted config overlay, represented by
`guard_v359.patch`, for only originalE2B/QAT/BF16/32K/TP1/PP1/async/V2/MTP4/
standard verification. Its complete source restores byte-for-byte when the
single declared exception is inverted.16native guard cases and17invalid
configuration cases pass. The native constructor and model have not run with
it. All installed and live guards remain unchanged. No GPU job is admitted.

V360 derives a prospective owner/cross-decoder work split. It preserves the
all-token global PLE projection and restricts only cross-layer work to required
terminal/committed generation rows. Six identity cases pass when no work can
be skipped. For a cold32,000prompt/768generation request, the analytic minimum
is37.13% of conventional full-prefill matrix work. This is neither measured
execution nor a new canonical observer. Keep conventional reference-compute
and actually required work distinct; skipped prefix rows receive no executed
useful-work credit. The existing ledger and50% goal gate remain unchanged.

Before any full-serving trial, test actual constructor/metadata composition
and native/candidate/native model behavior under the original precision,
verification and input policies. Retain failures and native repeatability
separately. Any subsequent observer needs independently reconciled owner/cross
positions; the current strict MTP observer continues rejecting fast-prefill.
Full paired task quality and continuous600seconds/all ten windows remain open.
