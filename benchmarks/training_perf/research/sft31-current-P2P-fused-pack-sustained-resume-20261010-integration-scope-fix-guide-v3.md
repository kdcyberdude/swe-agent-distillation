# Scope factory V3 held successor

The actual mount V2 six-update launch failed before model initialization because
the continuous route replaced the original V4 P2 helper-loader wrapper with its
inner manual-attention context. The nested base context then constructed the
original raw-resident `RawTrainingScope`, which has no `storage_guard` or layer
protocol. This V3 successor preserves that original V4 wrapper and calls the new
continuous GPU context through it. Its existing temporary helper swap selects
the privately composed P2 factory, and its existing finally restores the loader.

This is one runtime source assignment change plus new private artifact names.
The original tensor source c1f300403fc648ef63862db5c3a912d5adffbf1912a718d119b4ae07a65e499e,
fused attention core, numerical operations, objective, raw slots/cap, controller
stat/header guards and separately earned mount identities are unchanged. The
ledger remains the frozen mount-fix-ledger-v2.json. Backward prefetch is separate.

The targeted CPU proof enters the real nested context, observes its actual
generated Scope class and constructor owner provider, executes the unchanged
pre-model storage guard with descriptor OS metadata, and exercises actual scope
preload/audit/phase/private-VJP/close methods through the inherited callbacks.
Two modes complete the original warm plus Adam1 descriptor protocol. It also
reproduces the frozen V2 missing method and checks body/factory failure loader
and ACTIVE restoration. Only the distributed import and owner/tensor/stream
operations use metadata collaborators; no entire Scope callback is replaced.
The installed framework, model payload, GPU, queue and admission are untouched.
Actual model init, attention operations, runtime fit/finite and six updates
remain held. Prior frozen P2/GF lifetime and numerical evidence is reused.

Both actual late outer/main renders occur after complete factory mutations and
retain the prior source hashes. Both PREPs are default-off and dispatch-held.
Root owns independent source admission and subsequent bounded six-update job.
