# Prospective incident-family partition candidate

This separate [v3 CPU candidate](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/configs/evaluation_contract_family_partition_v3_CPU_candidate.json) leaves the frozen v2 contract, task data, canonical index and all historical training/validation/TEST84 records unchanged. It selects or launches no new episodes and is **not frozen or admitted**.

| Pool | Frozen v2 tasks | Proposed tasks |
| --- | ---: | ---: |
| Train |75|53|
| Validation |26|17|
| Test |28|18|
| Quarantine |0|41|

All 129 task numbers and instance IDs are preserved exactly once. The original TRAIN **#5 fastapi_14301** cluster `34b94784ee1ec56e` and historical TEST **#84 fastapi_14978** cluster `f66c6a08fcfb6a49` retain their roles and IDs. TEST84 is not reset or relabeled unused.

## Minimal deterministic repair

Preserve each existing v2 conservative cluster. Add only the already confirmed same-repository shared-issue link **#69 fastapi_14455 ↔ #30 fastapi_14459**, both tied to public issue 14454 in the [saved lineage audit](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/evaluation_metadata_lineage_audit_v1.json); merge and quarantine that whole cluster.

Quarantine every existing/confirmed cluster touching the three direct-reference pairs or 69 high-similarity crossing flags. These hints are **not promoted into incident-family facts**. The explicitly unresolved TRAIN5/#57 dependency-scope feature relation preserves TRAIN5 and quarantines **#57 fastapi_14262**. No rebalancing, new training curriculum or outcome-based choice occurs.

| Evidence | Disposition |
| --- | --- |
| Confirmed shared issue #69/#30 | Join once; quarantine both; preserve historical crossing. |
| Direct reference #33 fastapi_14964/#83 fastapi_14962 | Quarantine both pending incident/fix-lineage adjudication. |
| Direct reference #59 fastapi_14297/#67 fastapi_14430 | Quarantine both; later repair reference is a candidate, not an invented identical-defect proof. |
| Direct reference #21 fastapi_5077/#32 fastapi_9555 | Quarantine both pending incident-family disposition. |
| 69 saved similarity edges involving 31 tasks | Quarantine all endpoints' whole clusters; common boilerplate may explain scores. |
| Existing cluster mate #36 rich_3894 | Quarantine with flagged #6 rich_3882; do not split the frozen conservative cluster. |
| Related feature #5/#57 | Keep TRAIN5; quarantine #57; same incident is not asserted. |

The [why ledger](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/native_incident_family_partition_v3_CPU_proposal_v1.json) lists every quarantined task, original role/cluster, exact saved evidence case IDs, and whether quarantine was inherited from a cluster mate. The proposed active pools contain **zero remaining crossings among the reported exact-rule, direct-reference, similarity and explicit feature hints**. This bounded check does not prove hidden family cleanliness.

## Finite remaining metadata work

The queue has **73 edge dispositions**: 69 similarity pairs, 3 direct-reference pairs and 1 feature relation. Connected risk groups organize those cases; they are not asserted incident families. Use public issue/PR incident metadata to distinguish shared defects/fix lineage from separate incidents or boilerplate. Do not inspect verifier/reference patches or acting outcomes. Unresolved clusters remain quarantined; releasing any requires a separately reviewed prospective successor. No adjudication is needed merely to exclude the currently quarantined set.

ROOT can review and freeze the conservative candidate prospectively, without changing the already running workload or repeating historical evaluations. Any future execution must explicitly bind the approved new contract. Historical v2 results keep their original split and exposure limitations; the old validation task #1 remains reported even though this proposal quarantines it.

**Universal historical/base-model/local-agent exposure and pristine external independence remain unknown.** Repartitioning an existing corpus cannot repair those scientific claims. Neither this proposal nor zero known active crossings is an overall completion decision.
