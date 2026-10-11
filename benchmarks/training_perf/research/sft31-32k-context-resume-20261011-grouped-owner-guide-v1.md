# Grouped raw owner: frozen CPU preparation

The new packet implements a serial four-slot raw-weight owner protocol, its concrete caller-supplied CUDA transport, a genuine group56–59 operation fixture, and default-off native bootstrap seams. It supersedes the earlier grouped-guide-v1 first-blocker result as preparation. The old monotonic owner is not modified. GPU execution and full-model integration remain unqualified.

## Exact owner and weight lifetime

`bootstrap-v1.py` uses the pinned original `RawOwner`, original meta installer and original `OwnerFixedBase` class. It retains the native selector descriptors and original fixed-base forward/backward math. Canonical equal-byte shards are loaded once by the pinned original loader after root's native materialization/FSDP setup. All60 local shards remain resident (2,745,630,720 bytes). There are no steady-state checkpoint reads or projection-local collectives.

`transport-v1.py` allocates four disjoint reusable raw slots, totaling1,139,539,968 bytes: two local-capacity slots and two global-capacity slots. At each explicit group window, the backend drains actual FSDP Work and CUDA consumers, gathers four layers synchronously, verifies canonical input and typed-view identities, and retains all four raw layers through the whole window. A VJP leases its exact `ctx.spec['layer']`; it may run before saved-tensor unpack triggers group recomputation. It does not use whichever layer happened to be last selected for forward and introduces no new gather. Original owner descriptor, generation, dtype/shape and reduction controls remain inside the untouched native class.

Input readiness, consumer completion, backward return and storage retirement are separate transitions. Successful retirement drains FSDP/CUDA again, validates all four slots, clears prepared cache and only then marks slots reusable. Failure retains transport/partial bootstrap allocations and bindings until root's bounded process teardown. Shared store gates propagate the first local failure to the six-rank cohort before subsequent collective stages. A hung CUDA/NCCL call still requires root's external process timeout; a host gate cannot interrupt it.

The full60 CPU model schedules15 forward windows plus15 reverse-order backward windows, giving120 raw gathers per forward/backward pass. The mixed last-group operation gives8. The earlier165 serial-one-slot visit estimate is not this four-slot protocol. Per-projection VJPs add zero gathers. Modeled ordering and counts are not a claim about observed native autograd or FSDP execution.

## Native operation and bootstrap sequence

1. Root pins every packet file and native dependency, creates a fresh policy through its original native meta/selector setup, and calls `install_meta(..., enabled=True)` at that seam. Its default call rejects without touching the policy. Never convert a running two-buffer owner.
2. Root completes original materialization, FSDP wrapping and genuine lazy setup. The bootstrap requires the original61 FSDP states; it does not initialize them by modifying private fields or by running an unowned dummy forward. This lifecycle seam remains a root integration requirement.
3. Root skips graph, gate/up-cache and inner-MLP-checkpoint-bypass installers. Original `RecomputedMLP.forward`, layer checkpointing, arithmetic and FSDP hooks remain active. Root binds the reviewed actual32768 attention provider separately and retains the native mask representation.
4. Root supplies the bounded six-rank raw NCCL group, common fresh attempt UUID, metadata store and packet-verified cursor/transport modules to `after_native_fsdp(..., enabled=True)`. This reuses the exact existing `LayerProtocol.drain_FSDP` method without installing that protocol's old monotonic layer/VJP wrappers or completion checks. An existing live protocol cannot be reused.
5. `fixture-v1.py:run` accepts the genuine policy, private class, transport/weights, BF16 hidden tensor and incoming gradient of shape(1,32768,5376), positions0..32767 and native full/sliding masks. It preserves `UserDict`, native per-kind RoPE, absolute positions, original inner checkpoints and all parameter gradients. It runs complete `torch.autograd.backward`, not just an input-gradient shortcut. Successful exit restores owned decoder and private-class descriptors exactly. Failure retains them for process teardown.

The fixture covers the last mixed group56–59, including global59. It does not bind all60 group boundaries, warm/reset/Adam1, final selected-token logprobs or the SFT loss. It does not transform the earlier whole-model grouped function into a runtime training entry. Root still needs the native startup route, retained source/weight witnesses, admission, device mapping, process group setup, controller/allocator/NVML caps and teardown. No AP, queue job or launch command is supplied by this packet.

## CPU verification

`proof-v1.json` records six concurrent metadata-only mock ranks following the same complete DAG:120 gathers per pass, no VJP gathers, and24 injected failure cases (four cuts on each rank) where all ranks fail and retain storage. Early retirement, overwrite of live raw slots and retirement with an active VJP are rejected. This proof executes the cursor and mock transport, not CUDA or autograd.

`bootstrap-proof-v1.json` imports the pinned original owner and constructs its actual private class using a minimal framework stand-in. It executes the original no-input-gradient backward branch through the concrete transport's binding wrapper, verifies8 modeled gathers for the mixed group, and verifies exact private backward/owner raw restoration. It checks default-off rejection and all three native source pins. It does not exercise native tensor math, CUDA transport, checkpoint autograd or FSDP. The fixture and bootstrap compile on CPU. Neither proof is an independent review.

## Conditional allocator envelope

`envelope-v1.json` pins the root's immutable allocator receipts. The actual full32768 synthetic global attention operation has peak live6,685,728,768 bytes under both allocator settings. Expandable allocation reduces reserved peak from12,878,610,432 to6,761,218,048 bytes (11.99414 to6.296875 GiB) with the same finite/count evidence. Root retains its source/archive/cleanup closure; these are operation-capacity receipts only.

An indicative sum combines that6.296875GiB reserved operation observation with15 logical checkpoint boundaries (4.921875GiB), four transient inner boundaries (1.3125GiB), canonical shards and four raw slots (3.618 GiB combined). This is about16.15GiB before outstanding trainable/FSDP/optimizer state, prepared weights, other live activations, native workspaces, driver/NCCL allocations and fragmentation interactions. It is neither a measured full-model peak nor a proven upper bound; peak lifetimes can overlap differently. The residual to22GiB does not authorize a run or prove fit.

The receipt explicitly leaves distributed adoption unqualified. CUDA VMM peer visibility, six-rank NCCL/FSDP behavior, storage lifetimes and allocator compatibility must pass before distributed use of expandable segments. This packet changes no allocator environment and cannot inherit distributed qualification from the single-GPU operation. Numerical, training-quality, sustained performance and full-model-fit claims remain false.
