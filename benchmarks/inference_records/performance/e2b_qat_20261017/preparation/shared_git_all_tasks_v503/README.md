# All-task immutable pack seed and private preload gate

CPU502 passes the original three-task native/shared/native workspace and Git
isolation gates, with unloaded total setup near native and54–79%fewer setup
writes. CPU503 now builds a pack seed from all129canonical actor snapshots
(20.02GiB compressed source). Only original `.git/objects/pack` members are
retained; each source archive and member gets a hash and mode record. Inputs,
partial seeds and failures stay on Alex. No prior actor output, patch or grader
input contributes to this cache.

A new private prepared bundle copies V476's33pinned files and adds
the tested sharing helper, a read-only Git-seed mount and installation in its
single-threaded CPU preload. The existing setup observer is present only for
this CPU gate. The actual prepared preload must meet its unchanged45second
readiness bound; two real async setup forks must reproduce CPU502's baseline
trees, complete all original stages and restore observational methods. The
existing native pip seed and noTorch/noCUDA checks remain. The seed has no
writable alias in the sandbox. Model, actor, context, tools, sampling and quality
policies remain unchanged; no serving run or performance/quality promotion is
part of this admission.

The bound is900seconds,2CPUs/7GiB RAM with100GiB artifact-disk headroom and a
180second outer native-image witness. The queue initially rejects source pins
outside the repository before launching a job. That failure is retained as
`failed_local_pin_*`. Repository source mirrors are now pinned, with explicit
runtime-file hash verification before construction/launch. No pin check is
removed. The corrected CPU503 job is admitted through the shared queue.
