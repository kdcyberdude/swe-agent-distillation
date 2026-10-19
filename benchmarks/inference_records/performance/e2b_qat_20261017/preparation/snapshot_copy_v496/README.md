# Private native snapshot copies

CPU497 exits0 after33.82seconds. Three inventory/isolation regressions pass,
then the pinned image builds input-only caches from native extraction. A
separate container binds the cache read-only without a writable parent alias.
Two native-before/cached/native-after repeats run for each original canonical
input. All18 private environments pass strict initial path/type/byte/mode/
uid/gid/symlink/archive-mtime/internal-hardlink checks, distinct writable inodes,
equal native baseline trees and clean status. Read-only mutation rejection,
isolated candidate changes and unchanged future private copies also pass.
No actor, model or grader runs.

| Canonical task | Native median seconds | Cached-copy median seconds | Ratio |
| --- | ---: | ---: | ---: |
| #1 `rich_3471` | 0.3494 | 0.1136 | 3.077× |
| #4 `fastapi_14873` | 0.8868 | 0.3139 | 2.825× |
| #8 `requests_7505` | 0.1579 | 0.0314 | 5.022× |

The geometric mean ratio is3.521×, passing the original1.15× admission
threshold with no per-task ratio below0.90. These are standalone CPU extraction
timings, not a loaded setup/serving speedup, MFU or quality result. Cache
preparation costs8.54seconds in its separate container; the comparison takes
25.02seconds. Directory and incidental native-generated timestamps are not
equality invariants; archive-specified regular-file mtimes remain binding.

The initial queue preflight rejects outside-repository source-pin paths before
launch. Matching repository copies are pinned, and the worker independently
checks the actual frozen runtime files and seed before execution. This changes
no source bytes or evaluation gate. The [closed readout](closed_audit_v498.json)
records the successful protocol. Full129-input admission as servingUID0/GID0 is
required before model integration; existing serving sources remain unchanged.
