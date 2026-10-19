# Private index refresh follow-up

CPU501 passes the three-task native equivalence/isolation gate but is18–76%
slower in unloaded setup. Git object-file source uses pack timestamp refresh
and can write a loose duplicate when that refresh fails. This suggests a
read-only-alternate cost; source review alone is not installed-image attribution.

CPU502 adds native `git update-index -q --refresh` after original extraction
and alternate attachment. This refreshes private index stat data; the original
Git add/commit/tag baseline remains unchanged. Exit1 for an index entry needing
update remains eligible for original baseline handling; other failures abort.
All original four regressions and nine native/shared/native setups repeat,
including byte/mode/symlink/index/history equivalence, Git integrity, mutation
isolation and immutable-seed checks. Sources and original CPU501 prototype are
pinned. The same600second/2CPU/7GiB bound applies, all retained outputs on Alex.
No GPU/model/grader, numerical or quality policy changes are admitted here.

CPU502 closes with exit0 after66.07seconds. All four regressions and nine
setups pass the original byte/mode/symlink/Git/inode/mutation/seed gates.
Candidate setup is0.698/1.292/0.491seconds versus bracketing native means
0.701/1.305/0.489seconds; setup-write reductions are63.4/79.2/54.0%.
The first candidate regression is removed within these checks, without a
loaded speedup claim. See[closed_audit.json](closed_audit.json).
