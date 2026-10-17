Resident boundary correction v12

Use this model_decode.py and boundary.py in place of the sealed v11 driver, leaving v11 bytes unchanged. Apply task_names.patch after the v11 patch to a fresh isolated stage6. The driver requires a fresh unbound profiler-free resident runtime, exact original native bridge/epoch and actual token/position/logits tensors; it constructs canonical descriptors itself. Existing already-bound ONEPASS factories are deliberately rejected.

Before the sole launch, validate unchanged canonical runtime references, actual native storage intervals, all writable control/logit/native KV overlap, common physical device, original epoch/lifetime, and producer-event waits on the selected stream. No independent caller symbol table remains. All tests are CPU source/metadata fixtures; no model, CUDA import, code generation, or GPU correctness claim.

Next host check: primary applies v11+task_names patches and rebuilds runtime.cc/registrars; a separately admitted CPU-only real Cython graph/codegen must verify actual130/131 task names, 20424 tasks and sole final131 END producer. Full scheduler compilation and original ONEPASS GPU gate precede resident GPU admission.
