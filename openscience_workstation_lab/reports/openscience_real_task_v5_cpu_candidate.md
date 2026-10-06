# OpenScience real-task v5 CPU handoff

**Status: CPU qualified candidate; live launch remains blocked on a new parent-owned QAT service and independent review.** No GPU, Docker container, actor, task reset, or verifier ran in this implementation turn. The canonical first task remains **#9 `fastapi_14492`**. The model, rank-32 serving capacity, 65,536 configured total context, native OpenScience runtime, three-step/2,048-output/360-second actor smoke, existing reset/verifier, seven mounts, isolated Unix relay, and exact container cleanup are inherited from v4.

Independent v4 review rejected the archived server-config alias as a live-service proof and found no executable shared Docker lease. v5 adds `openscience_live_qat_v5.py` and an executable one-slot task manifest. Execution requires a parent-owned service manifest in `grpo_workstation_lab/experiments/QATSERVICEV1`, with GPU UUIDs 0/1/5, port 8023, a 7,200-second bounded service cap, a 0600 full-checkpoint hash preflight, 0600 selected-resident/PP worker receipts, and a 0600 pre-request attestation that binds their hashes, the server-config SHA, systemd invocation, cgroup, frontend PID and worker PIDs. The v5 helper re-reads the shared service and Docker-slot leases and live systemd invocation, actual frontend command, cgroup members, GPU worker UUID/PID/start ticks, exact 8023 listener owner, checkpoint inode/size/mtime, resident receipt hashes, selected checkpoint tensor bytes, compressed-tensors/Marlin metadata, and base-policy state. It checks the service's remaining runtime before admission and repeats identity checks before Docker, after bootstrap, after the actor, and before the verifier. A changed service causes episode failure rather than a verified result.

The task manifest requests no duplicate GPU allocation or port, eight CPU threads, 32+8 GiB host RAM, one Docker slot, a 3,600-second unit cap, and `uses_live_service=grpo-lab-qatservicev1.service`. Its lease artifact is a sibling of the create-only task episode directory. Parent admission must reconcile the active service and other jobs first. The service's real resident-witness generation and continued validity need their own implementation/review; v5 cannot create or claim those proofs. The previous NATURAL13 service is terminal, had a 900-second cap, and its monitor stopped after one request, so it cannot serve this run.

CPU evidence:

```text
/home/kd/anaconda3/bin/python3.12 -m unittest openscience_workstation_lab.tests.test_run_one_openscience_v5 -v
Ran 13 tests in 0.028s — OK

/home/kd/anaconda3/bin/python3.12 openscience_workstation_lab/adapters/run_one_openscience_v5.py --output-dir openscience_workstation_lab/experiments/OPENSCIENCEREALTASKV5 --service-root grpo_workstation_lab/experiments/QATSERVICEV1 --server-config grpo_workstation_lab/experiments/VLLM30V2NATURAL13/server_config.json --task-manifest openscience_workstation_lab/configs/openscience_real_task_v5_lease_candidate.json
dry_run=true; canonical #9 fastapi_14492; service_attestation_status=not_checked_in_dry_run
```

The dry run used archived NATURAL13 config **only for a static model/entrypoint check**. It neither treats that service as live nor creates an episode. Negative tests reject an absent task lease, archived attestation without an active service lease, an alias-matched wrong invocation, a changed main PID after an initial pass, a short service cap, and near expiry. The 13 tests also retain the v4 isolation and cleanup checks. No live-model claim follows from these tests.

Frozen SHA256 values:

| File | SHA256 |
|---|---|
| `adapters/run_one_openscience_v5.py` | `cb7a7eff150e877ac866b6b76d2cdf159cec6acc2c87883b93f47f1a774fbf5e` |
| `adapters/openscience_live_qat_v5.py` | `0b421e7ee5da9932a35d675bf28c65c2fe9c4a308ab125cf13563c75d9d86783` |
| `tests/test_run_one_openscience_v5.py` | `6a5d5eaa9fb605b596fbae0d0d931f20e95951dd00fc6c748eaa98a8c5cb0b45` |
| `configs/openscience_real_task_v5_lease_candidate.json` | `fcf2f2d1b231b84a3c2d93f00f6e9ff67bec2164fb937e9a24a49c24f3ad8535` |

**Next dependency:** parent or another authorized implementer creates a persistent, bounded `QATSERVICEV1` on 5090 GPUs 0/1/5, adapts the reviewed resident witness to that service without auto-stop, obtains independent prelaunch approval of both service and v5, and only then admits the one-slot task manifest. The initial service attestation must contain `status=live_selected_resident_identity_pass`, `attestation_limit=selected_resident_bytes_and_quant_structure_not_full_resident_equivalence`, the exact `server_config_sha256`, `checkpoint_full_hash_preflight_sha256`, invocation/main/cgroup identity, and three worker receipt digests. The task launcher itself fails closed until those artifacts and live identities exist.
