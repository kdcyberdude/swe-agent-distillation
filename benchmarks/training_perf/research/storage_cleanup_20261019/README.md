# Authorized Gemma/SWE storage cleanup, 19 October 2026

Completed: all 2,803 original targets were deleted with no deletion errors.
Host verification records 2,522.61 GiB reclaimed and 2,541.27 GiB free on Alex.
Protected inputs and all four prepared jobs' source-pin sets pass verification;
the original queue daemon is running with admission restored. Two directory
names were recreated with new inodes by ongoing preparation in other sessions;
their new contents were preserved.

The user authorized deletion of obsolete Gemma/SWE runs, logs, caches,
checkpoints and states across sessions, and explicitly chose to retain current
downloaded model and dataset inputs. This later authorization retires historical
raw runtime bytes that earlier experiment receipts described as retained.

Maintained source, tests, configurations, preparation scripts and the prepared
inference jobs' source dependencies were saved in local commits `ddbbf4ded60`
and `aad6870ff73` before deletion. The [source manifest](code_backup_manifest.json)
and [Git verification](code_commit_verification.json) cover 9,335 files. A
progress README continued changing in another session after that snapshot;
implementation files matched their committed bytes.

The [deletion manifest](deletion_manifest.json) enumerates 2,803 exact paths and
22 protected paths, with device/inode/mode guards. Models, datasets outside the
artifact trees, current comparison inputs, prepared source bundles, referenced
small runtime records, live file references and queue admission state are
preserved. No unrelated Alex project directory is in the deletion roots. The
idle queue was temporarily paused during execution and restored afterward.

The final authoritative result is [host verification](verified_completion.json).
Its capacity figures use the host's Alex filesystem. The bounded cleanup
container mounted child directories; its `/alex` parent resolved to the system
filesystem, so capacity figures in `cleanup.log` and `execution.json` are not
Alex measurements. Original execution records remain unchanged for audit.

Existing Git evidence remains historical evidence. Deleted raw tensors,
checkpoints, profiler payloads and workspaces cannot be replayed from their old
Alex paths. The deletion manifest and event ledger identify their retirement;
no performance or quality result is promoted by cleanup.
