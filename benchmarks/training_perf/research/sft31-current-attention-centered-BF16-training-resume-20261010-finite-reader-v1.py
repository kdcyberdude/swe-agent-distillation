"""Default-off centered Adam1 finite closure; exact original scanner seams."""
import hashlib
from pathlib import Path
import sys
import types

H = Path(__file__).resolve().parent
P = 'sft31-current-attention-centered-BF16-training-resume-20261010-finite-'
JOB = 'sft31_current_centered_BF16_attention_update1_resume_20261010_v1'
SCANNER = H/'sft31-current-GPU-accum-full-update1-resume-20261010-tensor-integrity-reader-v1.py'
SCANNER_SHA = '1c35b6510a5131f763ea638953572ce247f6f37ffe63c84996c8f01872d9452b'
PROVIDER = H/'sft31-current-replica-original6-training-resume-20261010-runtime-reader-v2.py'
PROVIDER_SHA = 'd15f8394ed1778241005d5c6c17dd237a6a8ef1ec7fc550fff79be98b0abf937'
RUNTIME_PIN = dict(path=str(H/'sft31-current-attention-centered-BF16-training-resume-20261010-runtime-readout-v1.json'),
    bytes=337631, sha256='ac8ada2fecdd78386bdd2c459d4224ed1f619458c5b52c29b96bae074d99071e')
COST = dict(CPU=45, math_threads=1, RAM_bytes=4*2**30, wall_seconds=90,
    metadata_source_bytes=16*2**20, payload_hard_bytes=351104240,
    stream_chunk_bytes=2**20, report_bytes=2*2**20, GPU_calls=0)
ACTIVE = H.parents[1]/'results/training_perf/gpu_queue/jobs'/JOB/'worker/candidate'
FILES = [str(ACTIVE/'adapters.full.safetensors')]+[str(ACTIVE/f'rank{i}.training-state.safetensors') for i in range(6)]
EXPECTED_BYTES = [87681600]+[46279480]*5+[32025240]

def require(ok, message):
    if not ok:
        raise ValueError(message)

def validate_binding(closure, proposal):
    require(closure['schema']=='centered_BF16_original_Adam1_metadata_closure_v1'
        and closure['runtime_metadata_closure_passed']
        and closure['source_archive_closure']['passed']
        and closure['source_archive_closure']['current_and_archived_sources_closed']
        and closure['source_archive_closure']['job_label']==JOB,
        'Closed exact centered Adam1 source/runtime job')
    require(closure['measured_loop_diagnostic']['updates']==1
        and closure['measured_loop_scope']['measured_batch_indices']==[0]
        and closure['measured_loop_scope']['warmup_batch_index']==0
        and [r['rank'] for r in closure['per_rank']]==list(range(6))
        and all(r['Adam_step_source_and_rows']==1 and r['initial220_rank_specific_exact']
                for r in closure['per_rank'])
        and all(v is False for v in closure['qualification'].values()),
        'Original warm/reset and genuine Adam1 rows; qualifications held')
    require(proposal['job_label']==JOB and proposal['metadata_closure']==RUNTIME_PIN
        and proposal['cost']==COST and proposal['single_full_payload_pass']
        and proposal['logical_payload_bytes']==COST['payload_hard_bytes']
        and [r['path'] for r in proposal['files']]==FILES
        and [r['bytes'] for r in proposal['files']]==EXPECTED_BYTES,
        'Exactly current terminal and six ordered states351104240B')

SEAMS = [
 ("    assert args.root_review and args.output and not args.output.exists()",
  "    assert args.root_review and args.output and not args.output.exists()\n    assert args.root_review.parent.resolve() == args.output.parent.resolve() == HERE\n    assert args.root_review.name.startswith(PREFIX) and args.output.name.startswith(PREFIX)"),
 ("PREFIX = 'sft31-current-GPU-accum-full-update1-resume-20261010-'",
  "PREFIX = 'sft31-current-attention-centered-BF16-training-resume-20261010-finite-'"),
 ("COST = dict(CPU=45, math_threads=1, RAM_bytes=512*2**20, wall_seconds=120,\n            metadata_source_bytes=128*2**20, payload_hard_bytes=512*2**20,\n            stream_chunk_bytes=2**20, report_bytes=2*2**20, GPU_calls=0)",
  "COST = dict(CPU=45, math_threads=1, RAM_bytes=4*2**30, wall_seconds=90,\n            metadata_source_bytes=16*2**20, payload_hard_bytes=351104240,\n            stream_chunk_bytes=2**20, report_bytes=2*2**20, GPU_calls=0)"),
 ("('torch', 'triton', 'numpy', 'cupy')",
  "('torch', 'triton', 'numpy', 'cupy', 'transformers', 'safetensors')"),
 ("TimeoutError('Integrity120s')", "TimeoutError('CenteredFinite90s')"),
 ("    assert hashlib.sha256(data).hexdigest() == review['provider']['sha256']",
  "    assert hashlib.sha256(data).hexdigest() == review['provider']['sha256'] == PROVIDER_SHA"),
 ("    budget.count(len(data) + Path(__file__).stat().st_size + args.root_review.stat().st_size)",
  "    budget.count(len(data) + FROZEN_SCANNER_BYTES + Path(__file__).stat().st_size + args.root_review.stat().st_size)"),
 ("    assert pin == review['metadata_closure'] and closure['runtime_metadata_closure_passed']",
  "    assert pin == review['metadata_closure'] == RUNTIME_PIN\n    validate_binding(closure, proposal)"),
 ("schema='GPU_accum_update1_single_pass_tensor_integrity_v1'",
  "schema='centered_BF16_Adam1_single_pass_tensor_integrity_v1',\n                  job_label=JOB, actual_productive_updates=1, GPU_calls=0, training_updates=0, framework_imports=0"),
 ("        assert sum(p.stat().st_size for p in files) == proposal['logical_payload_bytes']",
  "        assert all(base.stat_tuple(p) == row['stat'] for p,row in zip(files,proposal['files']))\n        assert sum(p.stat().st_size for p in files) == proposal['logical_payload_bytes']"),
 ("            metadata, pin = base.pin_json(path.with_suffix('.json'), budget); metadata_pins.append(pin)",
  "            metadata, pin = base.pin_json(path.with_suffix('.json'), budget)\n            assert pin == closure['actual_metadata'][str(path.with_suffix('.json'))]\n            metadata_pins.append(pin)"),
 ("CLOSED_GPU_ACCUM_UPDATE1_FINITE_ADAM1_AND_TERMINAL_SHARDS_PASS_ALL_QUALIFICATION_HELD",
  "CLOSED_CENTERED_BF16_ADAM1_FINITE_AND_TERMINAL_SHARDS_PASS_ALL_QUALIFICATION_HELD"),
 ("GPU_ACCUM_UPDATE1_TENSOR_INTEGRITY_HELD", "CENTERED_BF16_ADAM1_TENSOR_INTEGRITY_HELD"),
]

def transform(source):
    for before,after in SEAMS:
        require(source.count(before)==1,'One exact finite binding seam')
        source=source.replace(before,after,1)
    return source

def inverse(source):
    for before,after in reversed(SEAMS):
        require(source.count(after)==1,'One exact finite inverse seam')
        source=source.replace(after,before,1)
    return source

def load():
    require(not sys.flags.optimize,'Assertions must remain enabled')
    raw=SCANNER.read_bytes()
    require(len(raw)==7029 and hashlib.sha256(raw).hexdigest()==SCANNER_SHA,'Exact unchanged original Adam1 finite scanner')
    source=raw.decode()
    transformed=transform(source)
    require(inverse(transformed)==source,'Exact source inverse; original stream/Adam semantics preserved')
    module=types.ModuleType('centered_Adam1_private_finite_reader')
    module.__file__=str(Path(__file__).resolve())
    module.__dict__.update(validate_binding=validate_binding,JOB=JOB,
        RUNTIME_PIN=RUNTIME_PIN,PROVIDER_SHA=PROVIDER_SHA,FROZEN_SCANNER_BYTES=len(raw))
    exec(compile(transformed,module.__file__+':bound_original_finite_main','exec'),module.__dict__)
    return module

if __name__=='__main__':
    load().main()
