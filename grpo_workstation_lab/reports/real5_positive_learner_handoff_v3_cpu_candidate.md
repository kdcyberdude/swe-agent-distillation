# Real #5 handoff v3: closed CPU consistency result

**Status:** implementation candidate for independent review. No GPU, Docker, learner, or optimizer job ran.

The v2 handoff validates schema and caller-supplied hashes, but its synthetic fixture previously passed the actual `qat_full_update.verify_preparation()` entrypoint. The updater now requires an exact v3 kind, explicit update admission, and a matching record in a fixed parent admission registry at `grpo_workstation_lab/orchestration/real5_learner_admissions_v1.json`. The record must bind the exact proof, prepared output, source model, group and four independently reviewed raw-evidence file hashes. The registry does not exist yet. Thus current v2 proofs and the new v3 CPU consistency proof cannot start an update.

`real5_positive_learner_handoff_v3.py` reuses the existing K=6 binary-reward reconstruction and v2 consistency checks, then emits `learner_compatible=false`, `optimizer_admission=false`, all three step permissions false, and `independent_update_launch_authorized=false`. It does not claim live provenance or create an approval. Its writer preserves the prepared-rollout bytes and hashes, uses create-only files, and refuses modified evidence.

## CPU evidence

Command:

```
/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_real5_positive_learner_handoff_v2.py grpo_workstation_lab/tests/test_real5_positive_learner_handoff_v3.py grpo_workstation_lab/tests/test_qat_full_update.py
```

Result: **25 passed in 2.07 s**. The v2 fixture still constructs self-authored receipts/reviews and declares positive metrics, but its call to the real updater now raises `An independently admitted v3 live handoff is required`. The v3 negative writes the same forged source chain, verifies its reward has nonzero variance, and confirms that both its closed output and a caller-rewritten proof claiming positive flags fail at the updater. These are CPU/synthetic tests, not a live task, parity, or update result.

## Remaining admission work

The fixed registry is an operational parent/reviewer trust boundary, not a cryptographic boundary against another process with write access to that registry. The parent must freeze live capture and raw measurement files before independent review; the evaluator must recompute all-action parity, identity, gradients and resources from those bytes and approve their exact hashes. No registry entry should be written for the current synthetic fixture, archived parity failures (0.1014616 and 0.198512 nat), or a tied-reward group. The updater requires a fresh exclusive GPU lease separately. The current code cannot yet prove a genuine #5 group, all-action parity, 65,536-token call, compaction, update, resume, or evaluation.

## Source hashes

- `adapters/qat_full_update.py`: `89703c28f1a499116a03f6035be98ad6f1965c548b8924eb49cd2a0ea84b57ee` (final source; parent re-ran the focused suite: 25 passed in 2.05 s)
- `adapters/real5_positive_learner_handoff_v3.py`: `712bc739d1354332e480b87ecae9313d34cfbef63df4498efc0c815f30c753a1`
- `tests/test_real5_positive_learner_handoff_v2.py`: `488f2c6f5a04fd986d33f7b31677ea322ecf60f2746501b3c5f2d92f783f4e5b`
- `tests/test_real5_positive_learner_handoff_v3.py`: `6be331a5e3901bc7a734c860139a8409ce86c73fe6baac0c0ee8888d1a0181b7`
