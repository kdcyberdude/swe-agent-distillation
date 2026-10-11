# Root-installed source closure extension

v3 preserves frozen v2's exact operation, costs and run AST. Its worker AP is
root-owned `grpo-fullcycle-root-default-20261011-native-operation-admitted-v3.json`.
Root creates that record from `native-operation-PREP-v3.json`, changing only
default-off/dispatch flags and adding the existing root admission reference.
The pinned root review JSON must contain a nonempty `additional_source_sha256`
mapping of absolute Python source endpoint paths to SHA256 hashes. At most512
endpoints,1MiB each and64MiB total are accepted; conflicting PREP/review hashes
are rejected. Root supplies the actual transitive adapter and imported
FSDP/Gemma/attention/LoRA/checkpoint/Marlin endpoints rather than scanning the
entire Torch tree. Endpoint identity is checked before rank startup.

Both admission and `worker.queue_sources(plan)` validate the hash-bound review
bytes and every additional endpoint. The actual queue source map must be the
exact return of `queue_sources`: PREP sources plus additional endpoints plus
PREP/AP/review hashes. The queue PREP remains default off and omits root's
not-yet-created authority records. CPU proof uses an isolated imported module
and an owned test AP; it never creates the root AP or modifies installed files.

The retained v3 CPU receipt verifies a real installed safetensors endpoint,
rejection of its incorrect hash, rejection by queue-map generation, altered
review bytes and altered protected operation, and exact final queue-map join.
It read no model bytes and made no framework import or GPU call. Frozen v1/v2
sources and old receipts remain untouched. v2's guide and lifecycle receipt
still describe the operation and its unresolved arithmetic qualifications.
