# E4B training resume — 2026-11-07

The user authorized stopping ComfyUI and resuming E4B training. The original job was killed after2299 logged updates. Its latest intact checkpoint is step2000, including the adapter, all516 optimizer states and CPU/CUDA RNG state. Source, input hashes, model config, recipe and library versions match the original job. The remaining schedule ends at18816 updates;299 unsaved updates must be repeated. Saves remain every500 updates and at epoch boundaries6272/12544/18816.

The first admission attempt was rejected before model loading because SwarmUI restarted the terminated ComfyUI process. That failure is preserved. SwarmUI backend0 was then disabled using its supported ToggleBackend API; the frontend and other backends were preserved.

The admitted job is e4b-compaction-training-20261107-resume2.service, using the original UUID-leased launcher on GPU-1738707b-dfa6-96df-839a-a291d4272011, with CPU quota800%,128GiB memory and a260000-second runtime bound. The pinned trainer is unchanged and passed its numerical masked-loss gate. At this snapshot the process is active in startup validation; its manifest publishes restored counters after validation. No post-resume optimizer update is claimed by this startup receipt.

TensorBoard on localhost6006 has exactly one current-training run. A display-only prefix retains original steps1–2000; new worker/performance streams continue the same absolute step numbering. All original raw events, including the abandoned2001–2299 tail, remain intact. The CPU-only performance bridge uses the original pinned MFU readout.

The primary lab queue has no running jobs but reports the historical six-GPU mapping sensing error on this single-GPU host. The original launcher's UUID ownership and exclusive GPU lease checks passed independently; no admission guard was bypassed.

No trainer arithmetic/source/data/config changes or redundant GPU qualification were performed. Verification covered checkpoint hashes and saved state, exact source/data/recipe/library matching, successful UUID admission, numerical startup gate, service/GPU liveness and the single TensorBoard run.
