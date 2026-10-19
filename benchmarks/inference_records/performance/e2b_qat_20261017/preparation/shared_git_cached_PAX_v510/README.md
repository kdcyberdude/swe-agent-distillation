# Cached worktrees plus immutable Git packs: CPU gate

V504's audited clean short screen reaches39.97–40.28%MFU with24.52/26host
cores. Pack sharing avoids repeated pack writes, but still decompresses the
original archive. This candidate combines that qualified path with the
independently verified native snapshot cache: only the exact recognized native
archive-extraction command becomes a pipefail-protected uncompressed POSIX/PAX
tar copy without root Git packs. Original archive copying, circular-symlink
cleanup, Git alternate attachment/private index refresh and all later native
setup calls remain. Unknown/patch/base/direct-extractor paths keep native setup.

Both immutable inputs are completely verified and have read-only mounts without
writable aliases. Cache and pack-seed archive identities must agree. Existing
full-cache admission covers all129native inputs; this composition has its own
new gate and is not promoted by either prior result.

All205,552regular worktree files have fractional mtimes, so V509's unlaunched
default-format draft was withdrawn and preserved. Explicit POSIX/PAX format
retains fractional times. Seven regressions run first, including actual copied
bytes/modes/fractional mtimes/internal hardlinks and an explicit GNU-format
negative control. The same nine native/candidate/native full setups then run
on canonical#1`rich_3471`,#4`fastapi_14873`,#8`requests_7505` as servingUID0/GID0.
They require initial worktree bytes, mode, uid/gid, symlink, file-mtime and
hardlink equality; later native baseline/index/history/fsck; private writable
inodes and mutation/commit/gc/repack/reset; unchanged native controls and seed;
and restored aliases. Physical Git pack/index/alternate placement deliberately
differs. Initial metadata observation is included in extraction timings.

Bound:600seconds/2CPUs/7GiB RAM,540second native-image bound and24GiB Alex
headroom, with existing full caches reused. Fixtures/workspaces stay on Alex;
only the fresh UID0 fixture directories receive writable permissions. No
model, actor, grader or GPU runs. Pending performance and SFT work retain
priority. No extra serving change or quality/performance promotion is admitted
until native equivalence and complete preload bounds are verified.
