"""Default-off exact alias of the reviewed root memory assembler; root alone builds."""
import hashlib
from pathlib import Path
_file=Path(__file__).resolve()
_prior=_file.with_name('grpo31-native-TP2-peer-probe-memory-root-resume-20261011-assemble-v1.py')
_bytes=_prior.read_bytes()
if len(_bytes)!=4650 or hashlib.sha256(_bytes).hexdigest()!='9f1f39729bacf87e6d0d959bf09266b3611b5eaf3137a75a21656e6e846c8d07':raise ValueError('Exact frozen memory assembler')
_original=_bytes.decode()
_seams=[
 ("P = 'grpo31-native-TP2-peer-probe-queue-output-recovery-resume-20261011-'","P = 'grpo31-native-TP2-peer-runtime-readout-resume-20261011-'"),
 ("Q = 'grpo31-native-TP2-peer-probe-memory-root-resume-20261011-'","Q = 'grpo31-native-TP2-peer-runtime-readout-resume-20261011-latency-root-'"),
 ("P+'preparation-v5.json'","P+'latency-preparation-v1.json'"),
 ("P+'review-v5.json'","P+'latency-review-v1.json'"),
 ("len(registry) == 66","len(registry) == 79"),
 ("launcher = H/(P+'launch-v2.py')","launcher = H/'grpo31-native-TP2-peer-probe-queue-output-recovery-resume-20261011-launch-v2.py'"),
 ("Resolve native TP2 GPU IPC/NCCL eager and graph visibility before model sharding; no model or speed qualification.","Measure matched native CUSTOM/NCCL TP2 eager/graph CUDA-event latency with10warmups/30samples; hypothetical120row reductions only, no actor or gain qualification.")]
_source=_original
for before,after in _seams:
    if _source.count(before)!=1:raise ValueError('One declared assembler identity/decision seam')
    _source=_source.replace(before,after)
_inverse=_source
for before,after in reversed(_seams):_inverse=_inverse.replace(after,before)
if _inverse!=_original:raise ValueError('Whole prior root assembler inverse')
exec(compile(_source,str(_file)+':unchanged_memory_root_assembly','exec'),globals())
