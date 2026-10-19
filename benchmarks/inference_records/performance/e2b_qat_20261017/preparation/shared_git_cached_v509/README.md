# Withdrawn default-format composition

V509 was withdrawn before launch after metadata preflight finds fractional
file mtimes in all129canonical snapshots (205,552worktree regular files).
Its draft uncompressed tar stream used the default format. This would violate
the declared native timestamp equality gate. No worker or model ran; the
original frozen code, source snapshots, job, ready manifest and cancellation
receipt are retained. A confirmed live performance barrier prevented dispatch
while the one pending manifest was withdrawn; no unrelated queue state changed.

V510 uses explicit POSIX/PAX format and adds an actual fractional timestamp,
mode and hardlink regression with a GNU-format negative control. The original
file/metadata/Git/isolation gate remains binding. No quality tolerance or
measurement policy is relaxed.
