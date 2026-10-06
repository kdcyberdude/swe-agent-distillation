# OpenScience native fake v9 CPU candidate

V8 passed exact Docker inspection, isolated guest bridge readiness, numeric UID:GID and five writable-directory probes. The pinned OpenScience native CLI then returned a completed error before its first chat request. Its event log estimated the initial instructions, user message and tool schemas at 7,570 then 7,578 tokens, above the fake model's 6,451-token safe input budget from an 8,192 context and 1,024 output declaration. Automatic compaction did not make that first request fit. The child removed its exact owned Docker container and host socket; see `experiments/OPENSCIENCENATIVEFAKEV8/parent_terminal_summary.json`. This is a configuration failure in the fake diagnostic, not a Gemma or task-quality result.

V9 changes the fake provider declaration in `prepare()` to `context=65536` and `max_output=32768`. It retains the same deterministic fake responses, tool fixture, native binary, vendor revision, isolated Docker image and relay, mounts/limits, source pins, 45/60-second CLI deadlines, 120-second external timeout, 135-second unit cap, and exact-ID cleanup. The declaration exercises the native CLI's 65,536-token total envelope while the actual request remains small; it does **not** qualify a real model or a 32,768-input plus 32,768-output generation.

`PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /home/kd/anaconda3/bin/python3.12 -m unittest openscience_workstation_lab.tests.test_native_cli_fake_v9 -v` passed **9/9**. The new test checks the generated fake model config's exact context/output declaration. Inherited CPU tests cover the real long-path AF_UNIX bind and cleanup, Docker writable flag representation, wrong mount modes, strict isolation and ambiguous launch ownership. No v9 Docker or native run occurred.

| Artifact | SHA-256 |
| --- | --- |
| `tests/native_cli_fake_v9.py` | `359280389946ce9ac5ed4cbef541e0491ec17caaa170e21bf0e44a7a784bdf7a` |
| `tests/test_native_cli_fake_v9.py` | `d8a917ae25b964870f41dbb37ea10c49b041ae017c90b06e27d59062a31fe53f` |
| `configs/openscience_native_fake_v9_proposal.json` | `d96991bc2cce402ab5a65dd1efd0d667952bcbea091a6cf914c09708975f6b5d` |
| `configs/openscience_native_fake_v9_lease_manifest_candidate.json` | `f9bd0100354725c9b2b94bbecf61e1d3ba85a8600caaf2e7acb919b192906712` |

The exact candidate command is `/usr/bin/timeout -k 5s 120s /home/kd/anaconda3/bin/python3.12 /home/kd/Desktop/proj/gemma_swe/openscience_workstation_lab/tests/native_cli_fake_v9.py --execute --output-dir /home/kd/Desktop/proj/gemma_swe/openscience_workstation_lab/experiments/OPENSCIENCENATIVEFAKEV9`. It requests four CPU threads, 12 GiB host RAM including reserve, one Docker slot, no GPU, and a separate create-only `OPENSCIENCENATIVEFAKEV9_LEASE` artifact root. Parent launch awaits independent exact-byte review, fresh Docker/resource admission and exact terminal cleanup.
