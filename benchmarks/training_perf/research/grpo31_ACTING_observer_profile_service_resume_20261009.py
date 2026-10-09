"""Original create-only service/build/request functions under fresh profile scope."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import FunctionType

import grpo31_actor_gpu5_service_resume_20261008 as original
import grpo31_ACTING_observer_profile_core_resume_20261009 as d

SITE = Path(__file__).with_name('grpo31-ACTING-observer-profile-site-v2')
IDENTITIES = {'original_control':'RESUMHEADPP1ACTOBSOCT09C',
    'wall':'RESUMHEADPP1ACTOBSOCT09W', 'ranges':'RESUMHEADPP1ACTOBSOCT09R'}
PORTS = {'original_control':8091, 'wall':8092, 'ranges':8093}
private_tmp = original.private_tmp


def mode_for(identity):
    matches = [mode for mode,value in IDENTITIES.items() if identity == value]
    d.require(len(matches) == 1, 'One fresh fixed profiling identity')
    return matches[0]


def runtime_admission(mode):
    path = Path(__file__).with_name('grpo31-ACTING-observer-profile-preparation-v1.json')
    held = d.read(path)
    return dict(schema='grpo31_ACTING_observer_profile_runtime_admission_v1',
        root_authorized_once=True, held_preparation_sha256=d.sha(path),
        mode=mode, request_body_sha256=held['operand']['request_body_sha256'],
        fresh_service_required=True)


def source_pins():
    packet = d.read(d.PLAN)
    return {**packet['source_sha256'], str(d.PLAN.relative_to(d.ROOT)):d.sha(d.PLAN)}


namespace = dict(original.__dict__, d=d, SITE=SITE, source_pins=source_pins,
    __file__=str(Path(__file__).resolve()))
_build = FunctionType(original._build.__code__, namespace, original._build.__name__,
    original._build.__defaults__, original._build.__closure__)
_worker = next(node for node in original._tree.body
    if isinstance(node, ast.FunctionDef) and node.name == 'worker')
_worker = ast.parse(ast.unparse(_worker)).body[0]
changes = 0
for node in ast.walk(_worker):
    if isinstance(node,ast.Call) and ast.unparse(node.func) == 'env.update':
        node.keywords.append(ast.keyword(arg='GRPO_LAB_ACTING_OBSERVER_PROFILE_ADMISSION',
            value=ast.parse("str(out / 'profile-runtime-admission-v1.json')",mode='eval').body))
        changes += 1
if changes != 1:
    raise ValueError('Exactly one profile admission environment route required')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_worker],type_ignores=[])),__file__,'exec'),namespace)
worker = namespace['worker']
owned = FunctionType(original.owned.__code__, namespace, original.owned.__name__,
    original.owned.__defaults__, original.owned.__closure__)
namespace['owned'] = owned
_request = ast.parse(ast.unparse(next(node for node in original._tree.body
    if isinstance(node,ast.FunctionDef) and node.name=='request'))).body[0]
routes = {'output_ceiling':0,'HTTP_deadline':0}
for node in ast.walk(_request):
    if isinstance(node,ast.IfExp) and ast.unparse(node.test)=="m['diagnostic_role'] == 'actor'" and isinstance(node.body,ast.Constant) and node.body.value==128:
        node.body.value=2048;routes['output_ceiling']+=1
    if isinstance(node,ast.IfExp) and isinstance(node.test,ast.Name) and node.test.id=='capacity' and isinstance(node.orelse,ast.Constant) and node.orelse.value==35:
        node.orelse.value=120;routes['HTTP_deadline']+=1
if routes != {'output_ceiling':1,'HTTP_deadline':1}:
    raise ValueError('Exact original ACTING ceiling and bounded HTTP routes required')
exec(compile(ast.fix_missing_locations(ast.Module(body=[_request],type_ignores=[])),__file__,'exec'),namespace)
request = namespace['request']


def build(role, identity, port, authorized=False):
    mode = mode_for(identity)
    d.require(role=='actor' and port==PORTS[mode], 'Exact original PP1 and fresh mode port')
    value = _build(role,identity,port,authorized)
    value['resource_request']['timeout_seconds'] = 600
    value['acting_observer_profile_mode'] = mode
    runtime = json.dumps(runtime_admission(mode),sort_keys=True,allow_nan=False).encode()+b'\n'
    value['acting_observer_profile_admission'] = dict(
        path=str(Path(value['resource_request']['artifact_root'])/'profile-runtime-admission-v1.json'),
        sha256=hashlib.sha256(runtime).hexdigest())
    return value


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',action='store_true');parser.add_argument('--manifest',type=Path)
    args=parser.parse_args()
    d.require(args.worker and args.manifest is not None,'Explicit actual service manifest')
    worker(args.manifest.resolve())
