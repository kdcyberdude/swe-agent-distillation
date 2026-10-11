# Actor-local LoRA reload bridge

The bridge is default off and imports no framework. Supply the actual installed
`vllm.lora.lora_model.LoRAModel` class and actor-local adapter manager; this calls
`from_lora_tensors`, `add_adapter`, and `activate_adapter` directly. It does not
use the installed model-weight IPC reload engine, which does not register or
activate a LoRA slot automatically.

The original routes both use BF16 rank32, alpha64 and scaling2. E2B loads
`models/gemma-4-E2B-it` via the original `e2b_grpo_native_v2` factory, with35 q
and15 v pairs (100 tensors). Large loads
`models/gemma-4-31b-it-qat-w4a16-ct` via native factory25, with60 q and50 v pairs
(220 tensors); its frozen base remains the original packed-W4 QAT route.
Canonical exporter names are exactly
`base_model.model.model.language_model.layers.I.self_attn.{q_proj,v_proj}.lora_{A,B}.weight`,
as produced by `benchmarks/resum_training.py:peft_key`. The callback must supply
the exact original instantiated module names and full A/B shapes, not absent
shared-KV v projections. No A/B rescaling, transposition or invented layers is
performed here. `weights_mapper` is the actual actor model's mapper.

Root supplies already received actor-local GPU tensors and retains their donor
lifetimes independently. The bridge clones every detached tensor on that GPU.
Installed `from_lora_tensors` calls `.to(device,dtype)` which may alias inputs;
installed LoRA `optimize` multiplies B by scaling in place. The extra clones
ensure repeated reloads cannot multiply the learner or transport donor's B.

Root's `boundary(epoch)` holds rollout admission closed throughout the call,
and yields the exact witness checked in the bridge. The complete K6 group must
have finished, with no outstanding requests, KV ownership or graph epochs.
`source_lease_guard` checks installed source pins, actor GPU lease, full original
names/shapes, actual model class/manager identity, dtype, mapper, fresh adapter
capacity, free active slot and graph invalidation state. A manager that silently
evicts another live adapter is disallowed. Callback exceptions abort the call.
The actor-local synchronization callback joins activation copies before the
policy epoch is published and the old adapter is removed. Root must atomically
publish the new adapter ID/epoch to future requests; it must also hold this
boundary across both actors in a TP2 group. Local publication alone is not an
all-rank commit.

The manager changes activation metadata before completing every module copy.
Any failure after manager mutation therefore invokes `fail_closed(error)`;
this callback must poison the actor epoch and keep admission closed even after
the boundary exits. No partial-slot rollback or automatic retry is claimed.
Root may tear down/recreate the actor after retaining failure evidence.

TP2 is held: supply complete canonical tensors to each actor and let the actual
vLLM LoRA layer implementation slice its own TP shard. Do not pre-slice and
also let the manager slice. Q/K/V packed mappings, GQA replication, dimensions,
shared-KV omissions, dtype and numerical outputs need the root's isolated TP2
runtime probe. GPU transport, ownership, full-cycle latency, runtime memory,
reload correctness and training quality are unqualified by this CPU proof.

The strict CPU proof covers clone isolation under in-place B scaling, exact
operation order, successful publication before old retirement, default-off
rejection, busy epoch rejection and fail-closed partial activation. It hashes
the four actual installed LoRA source files without importing vLLM or reading
any model payload. It does not assert that a mocked reload qualifies a serving
worker.

## Concrete retained cycle and transport seams

`transport-v1.py` factors the proved direct driver peer copy and actor-local
IPC import into `PeerExport` and `receive_owned`. A strong live-export registry
holds source, readiness event and actor-device staging through the exact
epoch+nonce retirement ACK. Partial setup failures remain retained until owner
teardown. Root must prevent donor parameter mutation while copying; a storage
reference alone does not freeze values. Receiver returns only a synchronized
independent clone, after deleting the imported IPC tensor. Split the clone into
the canonical shapes recorded in `integration-proof-v1.json` and give those
views to the reload bridge. The full BF16 payload is 10,715,136 bytes for E2B
and 87,654,400 bytes for large. Large global attention has no v projection
because `attention_k_eq_v=True`, rather than cross-layer KV sharing.

`cycle-v1.py:bind_e2b_cycle` uses the exact original full-cycle source and keeps
all six fresh collectors, immutable capture source closure, group validation,
learner update and actor byte-load witness checks. It preserves the supplied
current private off-policy group identity and explicit protocol. Only the
cycle identity and learner retention witness become newly typed. Its original
`learn_export` callback now supplies update+GPU export; its original
`fresh_learner_reload` callback name now supplies an actual retained
adapter/Adam/RNG/step audit. The result explicitly records a retained audit,
with `fresh_process=False`, `adam_preserved=True` and
`rank_rng_preserved=True`. It cannot reuse a fresh-process restore claim.
No immutable original file is edited, and no protocol/admission is supplied.
Persisted checkpoints remain a separate milestone requirement; this hook does
not remove the need to qualify fresh-process recovery independently.

The actual installed actor seam is
`AsyncLLM.pause_generation(mode='wait', clear_cache=True)` →
`EngineCoreProc.pause_scheduler` → scheduler `PAUSED_NEW` and its idle future →
cache reset → `AsyncLLM.collective_rpc` to the real actor worker reload method →
all-rank same-epoch commit witnesses → `resume_generation`.
`quiescent_reload` follows these exact APIs and deliberately stays paused on
failure. Parent HTTP/tool request admission must close before this sequence,
and the worker method must additionally qualify graph/slot epoch state using
the bridge's guard. The synchronous in-process EngineCore rejects `mode='wait'`;
this hook requires the actual multiprocess AsyncLLM path. Prefix-cache clearing
belongs after request drain, not as a substitute for drain.

The large original diagnostic parent
`grpo31-original-K6-native-M2-actor-prep-resume-20261011-runtime-v1.py:request_and_capture`
calls `caller.run_pair` for only the first two requests and then the parent
cleans up its actor. That diagnostic is neither a complete-K6 boundary nor a
retained actor. A large parent must retain ownership across a genuinely complete
K6 collector and use the same actor-side pause/drain/reload seam; this packet
does not relabel the two-request diagnostic as full-cycle integration.

The source proof checks original K6 ordering, current private protocol identity,
rejection of old fresh-process witnesses, fail-closed actor pause behavior,
direct peer-copy argument order, donor retention and rejection of stale ACKs.
These are CPU mock/source checks; the root's actual peer probe supplies the
separate transport GPU evidence. Actual adapter-manager slot binding, TP2 and
complete-cycle timing remain held.
