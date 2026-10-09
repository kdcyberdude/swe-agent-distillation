"""Seal append-only private task admission repair; no GPU dispatch."""
import copy
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def link(path):return {'path':str(path),'sha256':sha(path)}
def write(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

oldfile=HERE/'e2b-next-TRAIN-group-resume-20261008-preparation-v1.json';old=read(oldfile)
worker=HERE/'e2b_next_TRAIN_collector_v2_resume_20261008.py';reader=HERE/'e2b_next_TRAIN_collector_readout_v2_resume_20261008.py'
proof=HERE/'e2b-next-TRAIN-group-resume-20261008-admission-CPU-proof-v2-final.json'
proof_source=HERE/'e2b_next_TRAIN_group_admission_CPU_proof_v2_resume_20261008.py'
oldworker=HERE/'e2b_next_TRAIN_collector_resume_20261008.py';before=oldworker.read_text();after=worker.read_text()
before_helper=before[before.index('def parent_admission():'):before.index('\n\ndef resource_task_collector')]
after_helper=after[after.index('def admission_terminal('):after.index('\n\ndef resource_task_collector')]
binding="    import e2b_offpolicy_parent_v1 as parent_basis\n    # All private derived admissions call this original body; only actual TRAIN task literal changes.\n    parent_basis.admission=parent_admission()\n"
oldcall="runtime=original.prepared();scope=runtime.main.__globals__;scope['__file__']=str(Path(__file__).resolve())"
newcall="runtime=bind_parent_task(original.prepared());scope=runtime.main.__globals__;scope['__file__']=str(Path(__file__).resolve())"
seams=[{'before':before_helper,'after':after_helper},{'before':binding,'after':''},{'before':oldcall,'after':newcall}]
expected=before
for seam in seams:
    assert expected.count(seam['before'])==1
    expected=expected.replace(seam['before'],seam['after'])
assert expected==after
failure_job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN7_K6_collectors_resume_20261008_gpu0_v2'
receipt=failure_job/'receipt.json';controller=failure_job/'worker/next-TRAIN-collector-controller.json'
assert read(receipt)['exit_code']==1 and read(controller)['error']=='ValueError: Original GPU/CPU/TRAIN#5/task/phase bounds changed'
seamsfile=HERE/'e2b-next-TRAIN-group-resume-20261008-private-admission-source-seams-v2.json'
write(seamsfile,{'schema':'e2b_next_TRAIN_private_admission_source_seams_v2','original_worker':link(oldworker),'new_worker':link(worker),
    'worker_seams':seams,'whole_worker_inverse_exact':True,'terminal_original_body_source':'e2b_offpolicy_parent_v2.module_source() renamed version exactly as original v3',
    'terminal_only_math_neutral_task_seam':{"before":"packet['task_id']=='fastapi_14301'","after":"packet['task_id']==_next_task"},
    'fixed_private_wrapper_cells':['previous','original_admission','original_admission','original','original_admission','original_admission','original_admission'],
    'CPU_reader_sole_seam':{'before':'e2b_next_TRAIN_collector_resume_20261008.py','after':'e2b_next_TRAIN_collector_v2_resume_20261008.py'},
    'cause':'The imported parent v1 function was not the privately executed v2/v3 terminal function in the actual admission closure. Bind that exact private namespace after original preparation; all wrapper gates remain unchanged.',
    'original_failed_receipt':link(receipt),'original_failed_controller':link(controller),'original_failure_retained':True})
files=[worker,reader,proof,proof_source,seamsfile,Path(__file__),oldfile,receipt,controller]
sources={**old['source_sha256'],**{str(p):sha(p) for p in files}}
prep=copy.deepcopy(old);prep.update(worker=str(worker),worker_sha256=sha(worker),source_sha256=sources,
    prospective_reader=link(reader),CPU_source_proof=link(proof),original_CPU_source_proof=old['CPU_source_proof'],
    private_admission_source_seams=link(seamsfile),previous_failed_receipt=link(receipt),previous_failed_controller=link(controller),
    preparation_version=2,actual_private_recursive_admission_qualified_on_CPU=True,
    hold_reason='Root exact source/resource/live-owner and prospective CPU admission required. Old v2 pre-parent task-admission failure retained; v3 dispatch is a new attempt with no old real rollout repeated.')
prep['packet']['source_sha256']=sources
pfile=HERE/'e2b-next-TRAIN-group-resume-20261008-preparation-v2.json';write(pfile,prep)
oldmanifest=read(HERE/'e2b-next-TRAIN-group-resume-20261008-manifest-preparation-v1.json')
manifest=copy.deepcopy(oldmanifest);manifest.update(label='e2b_next_TRAIN7_K6_collectors_resume_20261008_gpu0_v3',hold_reason=prep['hold_reason'],
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--plan',str(HERE/'e2b-next-TRAIN-group-resume-20261008-admitted-plan-v3.json'),'--output','{output}','--run'],
    source_sha256={**sources,str(pfile):sha(pfile)})
mfile=HERE/'e2b-next-TRAIN-group-resume-20261008-manifest-preparation-v2.json';write(mfile,manifest)
cpu=read(HERE/'e2b-next-TRAIN-group-readout-resume-20261008-preparation-v1.json');cpu.update(reader=str(reader),reader_sha256=sha(reader),
    CPU_source_proof=link(proof),original_CPU_source_proof=cpu['CPU_source_proof'],expected_job_label=manifest['label'],
    source_sha256={**sources,str(pfile):sha(pfile)},previous_failed_receipt=link(receipt),preparation_version=2)
cfile=HERE/'e2b-next-TRAIN-group-readout-resume-20261008-preparation-v2.json';write(cfile,cpu)
print(json.dumps({'status':'FROZEN_HELD_V2','worker':link(worker),'reader':link(reader),'proof':link(proof),
    'GPUpreparation':link(pfile),'manifest':link(mfile),'CPUpreparation':link(cfile),'source_seams':link(seamsfile),'sourcepins':len(sources)},indent=2))
