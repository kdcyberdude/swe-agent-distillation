# Retained benchmark inference records

This directory is tracked in Git. Include new records in benchmark commits and requested pushes. These records are retained evidence and must not be deleted during runtime-artifact cleanup. Runtime workspaces and model caches remain on `/alex`.

| Location | Preserved evidence |
| --- | --- |
| `episodes/` | Byte-exact runtime snapshots retained by `benchmarks/retain_inference.py`, with hashes and canonical task numbers. |
| `campaign/` | Inkling-2-Mini rollouts of the 129 public tasks. **Read `campaign/QUARANTINE.md` first:** only episodes marked `trusted` in `campaign/quarantine.json` are valid evidence or training data. |
| `performance/mirage_20261015/` | Six-GPU vLLM/Mirage comparison receipts, configurations, outputs, and retained startup failures. Runtime caches and profiler artifacts stay on `/alex`. |
| `repeat_20261014_manifest.json` | Index of the 176 episode/partial-attempt snapshots from the automatic October 14 repeat. |
| `recovered_pre_cleanup_20261013/` | 1,149 generated patch files recovered from the October 13 source archive, with their original archive paths and hashes. |
| `recovered_git_objects_20261014/` | 193 historical snapshot trees, including 190 unique trajectory/event files, recovered from unattached local Git objects. |
| `recovered_git_outcomes_20261014/` | Nine native GRPO grading/control records recovered from commit `0bb4a909127`. |

Each recovery manifest identifies its source and limitations. Missing model, harness, task, or outcome metadata stays unknown. Historical collection/quality experiments and the October 14 repeat do not reconstruct the original five-harness campaign or its missing scores.

## Reading snapshots

Normal episode files retain their names and bytes. If an episode file exceeds 64 MiB, its `retention_manifest.json` lists ordered `stored_paths`. Concatenating those paths produces the original file; its SHA256 is recorded alongside them. Changed snapshots are stored separately rather than replacing prior evidence.

Historical Git recovery stores each unique source blob once, gzip-compressed. Its `recovery_manifest.json` maps each original filename to `stored_path` or ordered `stored_paths`, the original byte count, SHA256, and Git blob ID. For one compressed object:

```sh
gzip -dc benchmarks/inference_records/recovered_git_objects_20261014/objects/OBJECT_ID.gz > /alex/gemma_swe_artifacts/restored-record.jsonl
```

For the split object, concatenate its manifest's ordered chunk paths and pipe the result through `gzip -dc`. All original bytes and Git blob IDs were verified during recovery. The largest stored file is 64 MiB, below Bitbucket's documented [100 MB push-block setting](https://support.atlassian.com/bitbucket-cloud/docs/reduce-repository-size/).

The archive does not contain host credentials, model weights, runtime workspaces, reference fixes, or verifier patches. Keep these evaluation records out of acting agents' workspaces and do not admit them as training data without the appropriate task/holdout contract.
