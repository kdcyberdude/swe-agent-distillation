# Emitted instructions match the already rejected full-value tile

The completed V587compile has the same98,304-byte storage requirement as the
existing full-value M64/K16/8warp/1stage candidate. The
[binary comparison](../global_attention_full_value_v502_cache/cross_session_K16_machine_code.json)
now also verifies identical ordered instruction/control encoding words and
static register/stack/local/shared declarations:6,864words onSM89and6,956onSM120.
Complete cubin hashes differ; this is not a claim of complete ELF/debug identity.

The [source comparison](../global_attention_full_value_v502_cache/cross_session_K16_equivalence.json)
already proves whole-module AST equality after removing only six initial host/
static guards. All four original operation shapes satisfy the guards. The
[matched closed operation](../global_attention_full_value_v502_cache/RESULTS.md)
passes original numerical checks but is1.82–1.86times slower than qualifiedM32
on5090and1.55times slower on4090. Guard additions provide no changed machine
instruction mechanism in these actual offline bindings.

This is existing negative evidence for considering an unchanged GPU rerun.
No queued or live source, manifest, job order, input byte or permission changes.
There is no new GPU timing, serving, MFU or task-quality result.
