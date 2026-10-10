SR V2 is held and default off. It preserves the frozen V1 reader, proof,
preparation and focused review as controls. V1 cannot be admitted because its
inherited TPv4 reader required equal initial hashes across distinct rank-local
FSDP shards. V2 selects the canonical frozen TPv5 reader through exact reversible
source seams. TPv5 differs from TPv4 in one predicate: the ordered six initial
hashes must match the corresponding retained control ranks. The existing exact
hash and parameter-name comparisons on each rank remain intact.

Before any actual source/archive/runtime/finite phase, V2 requires the complete
root review: GPU_AP, GPU_MF, GPU_source_admission, source_review_passed,
root_authorized_after_C0, leases_released, cost, job_label, reader,
lease_provider and state_descriptor_provider. The latter two must match the
canonical retained source pins and are checked as metadata first. The
postrun_source_archive_closure field is generated after the source phase and
passed to the inherited runtime validator; it is not an upfront user field.
Root owns every actual cost and source admission.

All dynamic V1 contracts remain exact: N is an integer in 1..512, the actual
common all-rank productive interval is at least 600 seconds, the first stopping
boundary is checked, and prefetch remains forward only. Raw gathers are
119+118*N, asynchronous gathers 59*(N+1), synchronous gathers 60+59*N, and
terminal slot epochs [89+88*N,30*(N+1)]. The original corpus, objective, tensor
math, mount identity and protected workload fields are unchanged. Any backward
prefetch successor needs a separate reader contract.

The source proof checks the canonical whole-source correction, distinct rank
hashes, swapped/missing ranks, each missing upfront root field, changed provider
pins, and gate ordering. It reuses the actual dynamic scalar/export controls at
N=1,6,73,512: all1320 Adam steps equal actual N; finite validation failure creates
no tiny gate; later bulky serialization failure retains the already written tiny
gate and compact failure receipt. Source descriptors and temporary scalar
controls make no actual runtime or finite claim. No model, archive, payload,
framework, GPU, queue or retained numerical fixture is read or executed.

The future reader cost remains CPU46, empty CVD, math threads1, RAM4GiB and
60 seconds total, with source/archive128MiB plus metadata/provider/headers32MiB
(aggregate160MiB), and one 351104240-byte finite payload pass. Actual execution
waits for root's successful original-six prerequisite, sustained AP/MF admission,
successful >=600s C0, released leases and reviewed cost. Tiny gate, finite report,
source/runtime closures and compact failure outputs use distinct V2 filenames.
Numerical accuracy, training quality, controlled performance, sustained MFU and
time to equivalent quality remain unqualified.
