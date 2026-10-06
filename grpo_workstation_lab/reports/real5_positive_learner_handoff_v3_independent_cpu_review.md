# Real #5 learner handoff v3 independent CPU review

**Verdict: PASS for a closed, nonadmissible CPU consistency artifact; FAIL as evidence of a live optimizer-ready handoff.** No learner GPU launch is authorized by this review.

The final reviewed SHA256 values match the corrected candidate report: `qat_full_update.py` `89703c28f1a499116a03f6035be98ad6f1965c548b8924eb49cd2a0ea84b57ee`, `real5_positive_learner_handoff_v3.py` `712bc739d1354332e480b87ecae9313d34cfbef63df4498efc0c815f30c753a1`, v2 fixture test `488f2c6f5a04fd986d33f7b31677ea322ecf60f2746501b3c5f2d92f783f4e5b`, and v3 test `6be331a5e3901bc7a734c860139a8409ce86c73fe6baac0c0ee8888d1a0181b7`. The candidate report initially carried an earlier updater hash; parent corrected it before this verdict. Recheck source bytes at any later admission.

V3 invokes the existing K=6 binary-verifier-reward and segment reconstruction, then forces `learner_compatible`, `optimizer_admission`, optimizer/scheduler/policy-step permissions, and `independent_update_launch_authorized` all false. Its writer checks the prepared output SHA and referenced source bytes, writes create-only files, and refuses a positive flag. The updater first rejects such a closed proof, rejects tied rewards, then requires a v3 kind, explicit positive admission, and a matching record in the fixed parent registry. That registry is currently absent. A caller-authored v2 proof and a v3 proof rewritten to claim positive flags both fail the real `verify_preparation()` in the focused tests. The zero-variance six-failure fixture is rejected before an update artifact is constructed.

The prospective positive path remains a trust boundary controlled by the parent and reviewer. The updater hashes the prepared file, proof, four named raw-evidence files, and an independent review JSON whose status and hashes bind the proof. It does **not** derive live identity, all-action parity, backward norms or resource minima from those raw files; those checks must be performed independently before the parent writes a registry admission. Registry file write access is assumed to be controlled operationally, not cryptographically. A synthetic registry plus synthetic review could authorize forged data if placed at that fixed path. The current archived parity failures (0.1014616 and 0.198512 nat) therefore remain blockers, and no positive registry entry should reference them. The updater also relies on a separate exclusive six-GPU lease at launch.

```text
/home/kd/anaconda3/bin/python -m pytest -q grpo_workstation_lab/tests/test_real5_positive_learner_handoff_v2.py grpo_workstation_lab/tests/test_real5_positive_learner_handoff_v3.py grpo_workstation_lab/tests/test_qat_full_update.py
25 passed in 2.08 s
```

The tests are synthetic CPU consistency and negative-admission checks. They do not establish a real six-attempt #5 group, nonzero live reward variation, matched all-action raw scores, rank-32 update, adapter synchronization, resume, compaction, or the 65,536-token case.
