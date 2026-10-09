"""Frozen original TRAIN CPU readout plus independent complete journal audit."""
import ast
import copy
from pathlib import Path
from types import FunctionType,SimpleNamespace
import grpo31_TRAIN7_readout_v5_resume_20261008 as prior
import grpo31_TRAIN7_action_journal_supervisor_resume_20261009_v2 as worker
import grpo31_TRAIN7_action_journal_CPU_audit_resume_20261009_v2 as journal

HERE=prior.prior.HERE
ROOT=prior.prior.ROOT
PREFIX=worker.PREFIX
LABEL='grpo31_TRAIN7_fastapi13786_epoch2_action_journal_resume_20261009_v2'
JOB=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
FORBIDDEN=prior.prior.FORBIDDEN
CHUNK_CALLS=8
read=journal.read_small
sha=journal.sha
require=journal.require
base=prior.prior.prior.audit.__globals__


def prepared(epoch):
    require(epoch==2,'Only original pending TRAIN7 epoch2')
    namespace=prior.prepared(epoch)
    namespace.update(__file__=str(Path(worker.__file__).resolve()),JOB=JOB,GPU_PLAN=worker.ADMITTED,
        GPU_PREP=worker.PREPARATION,MANIFEST_PREP=HERE/(PREFIX+'-manifest-preparation-v2.json'))
    function=namespace['archive_gate'];old='grpo31_TRAIN7_supervisor_v3_resume_20261008.py';new=Path(worker.__file__).name
    require(function.__code__.co_consts.count(old)==1,'Exactly one original archive worker identity seam')
    constants=tuple(new if x==old else x for x in function.__code__.co_consts);code=function.__code__.replace(co_consts=constants)
    require(code.replace(co_consts=tuple(old if x==new else x for x in constants))==function.__code__,'Exact full archive identity inverse')
    namespace['archive_gate']=FunctionType(code,namespace,function.__name__,function.__defaults__,function.__closure__)
    return namespace


def audit(spec,namespace):
    result=prior.prior.prior.audit(spec,namespace)
    plan=journal.read_small(worker.ADMITTED)
    result['executed_per_request_journal_audit']=journal.audit(result['binding'],result['capacity'],plan)
    return result


def actual_path(spec,mode,epoch):
    require(epoch==2,'Only original pending epoch2 CPU routes')
    old=prior.actual_path(spec,mode,epoch)
    return old.with_name(old.name.replace(prior.prior.supervisor.names(2),PREFIX).replace('-admitted-plan-v6.json','-admitted-plan-v2.json'))


# Keep the original admission body and its exact source/evidence equality. Only
# frozen held and append-only actual result paths use this new namespace.
tree=ast.parse(Path(base['__file__']).read_text()) if '_TRAIN7_routed_tree' not in base else base['_TRAIN7_routed_tree']('grpo31_TRAIN7_readout_resume_20261008.py')[0]
node=copy.deepcopy(next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='admission'))
seams=0
for item in ast.walk(node):
    if isinstance(item,ast.Constant) and item.value=='-preparation-v1.json':item.value='-preparation-v2.json'
    if isinstance(item,ast.Assign) and ast.unparse(item).startswith('expected = HERE / '):
        item.value=ast.parse('actual_path(spec,mode,epoch)',mode='eval').body;seams+=1
require(seams==1,'Exactly one original actual CPU route expression')
namespace=dict(base,supervisor=SimpleNamespace(names=lambda epoch:PREFIX if epoch==2 else (_ for _ in ()).throw(ValueError('Only epoch2'))),actual_path=actual_path)
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__+':original_admission','exec'),namespace)
admission=namespace['admission']
export_chunk=prior.prior.prior.export_chunk
join_chunks=prior.prior.prior.join_chunks
node=copy.deepcopy(next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='main'))
namespace=dict(base,prepared=prepared,admission=admission,audit=audit,export_chunk=export_chunk,join_chunks=join_chunks)
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__+':original_main','exec'),namespace)
main=namespace['main']

if __name__=='__main__':main()
