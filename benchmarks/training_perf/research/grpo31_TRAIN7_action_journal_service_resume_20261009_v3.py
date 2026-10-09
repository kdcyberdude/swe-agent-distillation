"""Original PP1/PP3 service code with ACTING-only journal authority routes."""
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import FunctionType
import grpo31_TRAIN7_service_resume_20261008 as prior

HERE=Path(__file__).resolve().parent
RUNTIME=HERE/'grpo31-TRAIN7-epoch2-action-journal-runtime-preparation-v3.json'
SITE=HERE/'grpo31-TRAIN7-action-journal-site-v2'
IDENTITIES={'actor':('RESUMHEADPP1TRAIN7JOURNALE2OCT09C',8081),
    'compactor':('RESUMFROZENTRAIN7JOURNALE2OCT09C',8082)}


def runtime_admission():
    held=json.loads(RUNTIME.read_text())
    return dict(held,default_off=False,root_authorized_once=True,
        held_preparation={'path':str(RUNTIME),'sha256':prior.d.sha(RUNTIME)})


def write_runtime(out,manifest):
    if manifest['diagnostic_role']=='actor':
        payload=json.dumps(runtime_admission(),sort_keys=True,allow_nan=False).encode()+b'\n'
        target=out/'train7-action-journal-runtime-admission-v2.json'
        prior.d.require(manifest['train7_action_journal_admission']=={'path':str(target),'sha256':hashlib.sha256(payload).hexdigest()},
            'Exact reviewed ACTING runtime authority bytes')
        with target.open('xb') as stream:stream.write(payload)


namespace=dict(prior.__dict__,__file__=str(Path(__file__).resolve()),SITE=SITE,write_runtime=write_runtime)
# Retain the complete original worker body, including env sanitation, GPU mapping,
# native model argv and process identity. Two additions only route journal authority.
node=copy.deepcopy(next(x for x in prior._tree.body if isinstance(x,ast.FunctionDef) and x.name=='worker'))
seams={'runtime_write':0,'runtime_env':0}
for i,x in enumerate(node.body):
    if isinstance(x,ast.Assign) and ast.unparse(x)=="tmp = private_tmp(m['id'])":
        node.body[i:i]=ast.parse('write_runtime(out,m)').body;seams['runtime_write']+=1;break
for x in ast.walk(node):
    if isinstance(x,ast.Call) and ast.unparse(x.func)=='env.update':
        x.keywords.append(ast.keyword(arg='GRPO_LAB_TRAIN7_ACTION_JOURNAL_ADMISSION',
            value=ast.parse("str(out/'train7-action-journal-runtime-admission-v2.json') if m['diagnostic_role']=='actor' else ''",mode='eval').body))
        seams['runtime_env']+=1
if seams!={'runtime_write':1,'runtime_env':1}:raise ValueError('Exactly two original worker authority routes')
exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),__file__,'exec'),namespace)
worker=namespace['worker']
# source_pins uses original code, retaining every original transitive source.
def source_pins():
    pins=prior.source_pins()
    held=json.loads(RUNTIME.read_text())
    pins.update({str(Path(p).relative_to(prior.d.ROOT)):digest for p,digest in held['source_sha256'].items()})
    pins[str(RUNTIME.relative_to(prior.d.ROOT))]=prior.d.sha(RUNTIME)
    return pins

namespace['source_pins']=source_pins
_build=FunctionType(prior._build.__code__,namespace,prior._build.__name__,prior._build.__defaults__,prior._build.__closure__)
private_tmp=prior.private_tmp
owned=prior.owned
request=prior.request


def build(role,identity,port,authorized=False):
    prior.d.require((identity,port)==IDENTITIES[role],'Fresh exact original role/port')
    # The original wrapper adds its full TRAIN source packet after _build.
    value=_build(role,identity,port,authorized)
    value['source_sha256'].update(prior.d.read(prior.d.PLAN)['source_sha256'])
    value['source_sha256'][str(prior.d.PLAN.relative_to(prior.d.ROOT))]=prior.d.sha(prior.d.PLAN)
    value.update(genuine_episode_source_eligible=True,full_cycle_admission=False)
    if role=='actor':
        value['resource_request']['disk_output_quota_gib']=32
        raw=json.dumps(runtime_admission(),sort_keys=True,allow_nan=False).encode()+b'\n'
        value['train7_action_journal_admission']={'path':str(Path(value['resource_request']['artifact_root'])/'train7-action-journal-runtime-admission-v2.json'),
            'sha256':hashlib.sha256(raw).hexdigest()}
        value['journal_artifact_budget']={'combined_capture_journal_ceiling_bytes':32*2**30,
            'original_numeric_reserve_bytes':2*2**30,'explicit_additional_disk_reserve_bytes':32*2**30,
            'original_ACTING_output_quota_GiB':16,'new_ACTING_output_quota_GiB':32}
    return value


if __name__=='__main__':
    parser=prior.argparse.ArgumentParser(description=__doc__);parser.add_argument('--worker',action='store_true');parser.add_argument('--manifest',type=Path)
    args=parser.parse_args()
    if args.worker and args.manifest:worker(args.manifest.resolve())
    else:print('{"status":"DEFAULT_OFF","service_launches":0}')
