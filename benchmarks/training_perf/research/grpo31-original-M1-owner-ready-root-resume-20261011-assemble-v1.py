"""Reuse the frozen root admission with compiler/readiness provider bindings."""
import hashlib
from pathlib import Path

H = Path(__file__).resolve().parent
PRIOR = H/'grpo31-original-M1-root-resume-20261011-assemble-v1.py'
raw = PRIOR.read_bytes()
assert hashlib.sha256(raw).hexdigest() == 'b1f54bb8a42c33e44dd723e3e15428105d7c1c1d202e1e293d17fafb53659c21'
original = raw.decode()
seams = [
    ("P = 'grpo31-original-M1-root-resume-20261011-'", "P = 'grpo31-original-M1-owner-ready-root-resume-20261011-'"),
    ("Q = 'grpo31-original-M1-root-dispatch-prep-resume-20261011-'", "Q = 'grpo31-original-M1-owner-ready-root-dispatch-prep-resume-20261011-'"),
    ("R = 'grpo31-original-M1-runtime-next-resume-20261011-'", "R = 'grpo31-original-M1-owner-ready-recovery-resume-20261011-'"),
    ("IDENTITY = 'RESUMHEADPP1M1CAP11D'", "IDENTITY = 'RESUMHEADPP1M1CAP11F'"),
    ('PORT = 18794', 'PORT = 18796'),
    ("LABEL = 'grpo31_original_first_ACTING_M1_capture_resume_20261011_gpu0_v1'", "LABEL = 'grpo31_original_first_ACTING_M1_owner_ready_capture_resume_20261011_gpu0_v1'"),
    ('a15db121dc659b6df35f9bce66f7d361ce19a175320bb4ed88bf43ae5f9912b9', 'e19d141cd5ad5107b41529e930b7079a439c73610a47a93190e85bf6b1c42dee'),
    ('9a508141ec2eaa36871a400a90c9ce2407c574e59f86c7bca862a9600e52cae9', 'af4a39b238c19051e691ad2018b0ac94ff0abe31a861edd8f80726982fcb6f7b'),
    ('3aef4b82884a9a79496b3176f154d529a0a4aa64a557d2a06df486a3fe50743a', 'c4fd67b2a605f90d3aa42f1b68b01755e09576201e29438e30d4d6ea240e292c'),
    ("assert helper.PRIVATE_PREP['bytes'] == 64082", "assert helper.PRIVATE_PREP['bytes'] == 70505"),
    ('        command=[\'/usr/bin/python3\', \'-B\', str(wrapper_path)', "        command=['/usr/bin/python3', str(wrapper_path)"),
    ('cpu_threads=9, math_threads=1', 'cpu_threads=9, worker_threads=1'),
    ('        source_sha256=providers, output_artifact_limit_bytes=16*2**30)',
     '        source_sha256={str(ROOT/k): d for k,d in providers.items()}, output_artifact_limit_bytes=16*2**30)'),
    ('    runtime.cleanup_API_preflight()\n',
     "    runtime.cleanup_API_preflight()\n    cpu_result = json.loads(read(H/'grpo31-original-M1-compiler-ready-root-dispatch-prep-resume-20261011-root-Dynamo-CPU-result-v2.json'))\n    assert cpu_result['passed'] and cpu_result['old_guard_error'] and cpu_result['all_outputs_exact']\n"),
    ("    providers[str(Path(__file__).relative_to(ROOT))] = ref(Path(__file__))['sha256']\n",
     "    providers[str(Path(__file__).relative_to(ROOT))] = ref(Path(__file__))['sha256']\n    providers[str(PRIOR.relative_to(ROOT))] = hashlib.sha256(raw).hexdigest()\n"),
]
compiled = original
for before, after in seams:
    assert compiled.count(before) == 1, before
    compiled = compiled.replace(before, after)
inverse = compiled
for before, after in reversed(seams): inverse = inverse.replace(after, before)
assert inverse == original
exec(compile(compiled, str(PRIOR)+':compiler_ready_root_bindings', 'exec'), globals())
