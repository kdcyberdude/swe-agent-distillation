# Extraction optimization admission

The independently closed loaded-stage profile identifies snapshot extraction
as the large setup cost:7.54seconds median wall/0.62seconds median CPU per
fully contained call. Baseline Git median is0.37seconds; complete-gate residual
median is0.0075seconds. These different cohorts are not an additive wall-time
breakdown. Existing16-slot saturation and I/O pressure motivate an extraction
experiment, not more setup slots or removal of task inputs.

CPU492 is a queued CPU1/512MiB/30second capability probe on the actual Alex
filesystem. It creates one synthetic1MiB input and requests an explicit
copy-on-write clone. Success requires identical initial bytes, distinct private
inodes and isolated mutation. Unsupported cloning is diagnostic; no writable
hardlink or shared workspace fallback is admitted. Current model/data, native
actor setup and quality policy stay unchanged.

Any later extracted-snapshot cache must first compare against native setup on
the same canonical inputs: all file bytes/modes/symlinks, independent writable
inodes, mutation isolation, native baseline tree/status, paths and setup CLI
behavior. Cheap representative CPU gates precede another full loaded screen.
Archive identity, source/version keys and read-only cache binding are required;
no prior acting-model result, patch or verifier data may seed a new actor.
The actual useful-MFU/prefill/generation/energy/bandwidth and original context/
quality gates remain. No cache implementation or speedup is claimed here.
