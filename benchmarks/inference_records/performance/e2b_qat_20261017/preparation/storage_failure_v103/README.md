# Artifact storage unavailable, 2026-10-18

At01:19:47UTC (06:49:47IST), the kernel reports `nvme0` controller down,
`CSTS=0xffffffff`, followed by reset failure `-19` and device disablement.
Ext4 aborts its journal and remounts `/alex` read-only. `lsblk` subsequently
reports zero bytes for `nvme0n1`; reads of existing artifact directories and
metadata return `EIO`. This establishes an unavailable controller/filesystem,
not a diagnosis of permanent media failure or of the underlying cause.

The V91 inference controller PID2833758 is absent. The owned inference Docker
container has exited; no Docker containers or queue daemon remain running at
the diagnostic check. Queue status and completion records are unreadable.
Do not infer a successful exit or a valid600-second measurement from missing
records. The failure occurs before the scheduled01:20:48.9UTC measurement end.

The last successful partial observation at01:16:32UTC had484 completed task
attempts and no reported errors. At01:18:14UTC, the sampled cgroup held172.58GiB,
including89.46GiB anonymous memory,77.90GiB file cache and12.45GiB dirty file
pages. These partial observations do not qualify MFU, task quality or the full
interval. The earlier V98 warm-up syscall evidence is separately preserved on
the healthy repository disk and is not evidence of the controller failure's
cause.

The speculative native witness V96 and mmap-ledger ADK screen V101 were queued
before this failure. Their source, specifications, preparation copies and CPU
receipts remain on the repository disk. The artifact-side prepared bundles,
weights, compile cache and queue state cannot currently be verified. Their
native checks remain pending, not passed.

Recovery requires making the artifact controller/storage accessible, checking
filesystem integrity while safely offline where appropriate, and verifying
retained inputs/checkpoints/results before restarting the queue. No remount,
filesystem repair, controller reset, device rebind, kernel power-setting
change, reboot, cleanup or data deletion was attempted. A reboot or offline
repair affects the shared workstation and needs operator coordination.

The normal artifact location is unavailable, so these failure diagnostics are
stored on the healthy repository disk as an exception. Failed reads and kernel
messages remain in this directory; previously retained inference evidence and
original source pins are not changed.

The [V104 recheck](recheck_v104.json) confirms controller sysfs state `dead`,
zero-byte block-device size and persistent read-only/EIO conditions. A bounded
read-only SMART probe cannot open the controller (`Resource temporarily
unavailable`); it provides no media-health assessment. V91, the queue daemon
and Docker containers remain stopped. This is the second consecutive goal turn
with the same external storage blocker; the goal remains active.

The [V105 blocked audit](blocked_audit_v105.json) confirms the same condition
for the third consecutive goal turn: controller dead, zero-byte device,
read-only filesystem, inaccessible original model and no live inference/queue
processes. CPU preparation and diagnostics are preserved; further useful
inference validation requires storage recovery. The goal is blocked, not
completed.
