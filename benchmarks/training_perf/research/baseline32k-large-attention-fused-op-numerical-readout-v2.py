"""Closed retry readout: masked-zero regression and genuine tail-gradient screen."""
import argparse
import importlib.util
import inspect
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'


def load(suffix,name):
    spec=importlib.util.spec_from_file_location(name,HERE/(PREFIX+suffix))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


old=load('numerical-readout-v1.py','frozen_closed_numerical1')
resources=load('compiled-resources-v1.py','closed_compiled_resources')
LABEL=resources.LABEL;JOB=resources.JOB
source=inspect.getsource(old.run)
edits=[("numerical-admitted-v1.json","numerical-admitted-v2.json"),
    ("baseline32k_large_fused_KV_closed_numerical_readout_v1","baseline32k_large_fused_KV_closed_numerical_readout_v2"),
    ("        result['cases'].append(case)",
     "        if value['case_role']!=plan['case_roles'][label]:raise ValueError('Actual unchanged per-case gradient scope')\n        case.update(case_role=value['case_role'],general_VJP_qualification_eligible=value['general_VJP_qualification_eligible'])\n        result['cases'].append(case)"),
    ("    with destination.open('x') as handle:",
     "    result['compiled_resources']=resources.run()\n    result['nonzero_general_gradient_diagnostic_pass']=any(c.get('case_role')=='nonzero_general_gradient' and c.get('nonzero_incoming_proven') and c['operation_diagnostic_screen_pass'] for c in result['cases'])\n    result['zero_full_scope']='Masked-zero regression only; does not qualify a general incoming-gradient case'\n    with destination.open('x') as handle:")]
changed=source
for before,after in edits:
    if changed.count(before)!=1:raise ValueError('One exact readout routing/scope seam')
    changed=changed.replace(before,after,1)
inverse=changed
for before,after in reversed(edits):
    if inverse.count(after)!=1:raise ValueError('Unique source inverse')
    inverse=inverse.replace(after,before,1)
if inverse!=source:raise ValueError('Unchanged original closed identity/error/timing readout')
scope=dict(old.run.__globals__,LABEL=LABEL,JOB=JOB,resources=resources)
exec(compile(changed,__file__+':scope','exec'),scope)
run=scope['run']

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.output is None:print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"fixture_payload_reads":0}')
    else:run(args.output)
