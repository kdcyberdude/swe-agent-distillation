# Immutable Git pack sharing: CPU admission

The loaded setup-stage profile identifies snapshot extraction as the largest
observed setup span (9.31seconds mean wall versus0.91seconds CPU). This candidate
retains original snapshot worktree/index/refs and private new Git objects, but
omits each archive's `.git/objects/pack` files during native extraction and adds
a native Git alternate pointing to that archive's immutable pack seed. The seed
contains only pack members from the original actor snapshot, with archive and
member hashes/modes pinned. Its Docker mount is read-only and has no writable
alias in the sandbox. Unsupported extraction paths retain the original method.

CPU501 admits four regressions before nine full native-image setups:
native/shared/native on canonical #1`rich_3471`, #4`fastapi_14873` and
#8`requests_7505`. Each uses the same previously verified native pip seed.
The gate requires equal worktree bytes/modes/symlinks, baseline tree and parent,
tracked index, history and clean status; successful native Git integrity checks;
private file inodes and commit/gc/repack/reset; unchanged control workspaces and
an unchanged read-only seed. Pack storage and physical Git inventory intentionally
differ. Original setup aliases must restore. No actor, model, GPU, grading or
reference-fix access occurs. The source-pinned bound is600seconds,2CPUs/7GiB RAM,
with all retained runtime workspaces/fixtures/seeds on Alex.

This is a setup feasibility and isolation gate. Unloaded CPU timings do not
establish loaded setup throughput, end-to-end MFU, power/bandwidth improvement,
acting-model quality or submission-environment equivalence. Original model,
context, numerical and zero-loss quality gates remain. No serving integration
or GPU candidate is admitted before this CPU result is reviewed.

The repeated user approval for the historical35.95GiB cache proposal is already
fulfilled by the V419 execution receipt. All226approved paths are absent on
this admission check; no additional deletion was performed.

CPU501 closes with exit0 after68.92seconds. Four regressions and all nine
setups pass the declared worktree/Git/private-inode/mutation/seed gates.
Compared file counts are547/3,083/155.
Full setup takes1.054/2.319/0.582seconds with sharing, versus native bracketing
means0.712/1.318/0.495seconds:18–76%slower. Setup writes fall48–71%.
The original helper and complete timing/isolation receipt are retained in
[closed_audit.json](closed_audit.json), with source resolution verified.
No GPU candidate is admitted from this slower result. CPU502 separately
tests native index refresh before the unchanged baseline Git command.
