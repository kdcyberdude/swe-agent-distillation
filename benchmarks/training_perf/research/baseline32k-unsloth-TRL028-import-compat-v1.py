"""Narrow isolated TRL0.28/Transformers5.5 availability-return compatibility."""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
EXPORT=HERE.parents[2]/'benchmarks/results/training_perf/baseline32k-unsloth-import-compatibility-source-v1'
TARGET=Path('/env/venv/lib/python3.12/site-packages/trl/import_utils.py')
BEFORE='from transformers.utils.import_utils import _is_package_available'
AFTER='''from transformers.utils.import_utils import _is_package_available as _transformers_is_package_available


def _is_package_available(pkg_name, return_version=False):
    value = _transformers_is_package_available(pkg_name, return_version=return_version)
    if return_version:
        return value
    return bool(value[0]) if isinstance(value, tuple) else bool(value)'''

def digest(raw):return hashlib.sha256(raw).hexdigest()
def revised(raw):
    code=raw.decode();assert code.count(BEFORE)==1 and AFTER not in code
    changed=code.replace(BEFORE,AFTER,1)
    assert changed.count(AFTER)==1 and changed.replace(AFTER,BEFORE,1)==code
    compile(ast.parse(changed),'<isolated TRL availability compatibility>','exec')
    return changed.encode()

def proof():
    original=(EXPORT/'trl/import_utils.py').read_bytes();changed=revised(original)
    hf=(EXPORT/'transformers/utils/import_utils.py').read_text();tree=ast.parse(hf)
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_is_package_available')
    scope=dict(importlib=SimpleNamespace(util=SimpleNamespace(find_spec=lambda _:None)))
    exec(compile(ast.Module(body=[function],type_ignores=[]),'<actual retained HF availability function>','exec'),scope)
    false_tuple=scope['_is_package_available']('weave')
    assert false_tuple==(False,None) and bool(false_tuple)
    wrapper=next(n for n in ast.parse(changed).body if isinstance(n,ast.FunctionDef) and n.name=='_is_package_available')
    cases=[]
    for value,return_version,expected in [((False,None),False,False),((True,None),False,True),
        ((False,'N/A'),True,(False,'N/A')),((True,'1.2.3'),True,(True,'1.2.3')),
        (False,False,False),(True,False,True)]:
        s=dict(_transformers_is_package_available=lambda *a,**k:value)
        exec(compile(ast.Module(body=[wrapper],type_ignores=[]),'<actual compatibility wrapper>','exec'),s)
        got=s['_is_package_available']('fixture',return_version=return_version)
        assert got==expected and (got is value if return_version else type(got) is bool)
        cases.append(dict(backend_value=value,return_version=return_version,expected=expected,passed=True))
    return dict(passed=True,original_source_sha256=digest(original),patched_source_sha256=digest(changed),
        original_false_tuple_truthy=True,fixture_cases=cases,whole_source_inverse=True,
        frameworks_GPU_Docker_package_calls=0,patch_applied=False,
        source_scope='Pure actual-source compatibility fixture; no fake optional module or runtime availability stub.')

def apply():
    assert os.environ.get('BASELINE32K_TRL028_COMPAT_ROOT_ALLOWED')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert os.sched_getaffinity(0)=={44} and Path(sys.prefix)==Path('/env/venv') and not list(Path('/dev').glob('nvidia*'))
    assert importlib.metadata.version('trl')=='0.28.0' and importlib.metadata.version('transformers')=='5.5.0'
    # The root sends exact exported source identities in the actual apply packet.
    original=TARGET.read_bytes();assert digest(original)==os.environ['TRL028_ORIGINAL_SOURCE_SHA256']
    changed=revised(original);assert digest(changed)==os.environ['TRL028_PATCHED_SOURCE_SHA256']
    backup=Path('/env/receipts/TRL028-import-utils-original-v1.py');receipt=Path('/env/receipts/TRL028-import-compat-v1.json')
    assert not backup.exists() and not receipt.exists()
    with backup.open('xb') as stream:stream.write(original)
    temp=TARGET.with_name(TARGET.name+'.baseline32k-compat-v1.tmp')
    with temp.open('xb') as stream:stream.write(changed)
    os.chmod(temp,TARGET.stat().st_mode & 0o777);os.replace(temp,TARGET)
    assert digest(TARGET.read_bytes())==digest(changed) and digest(backup.read_bytes())==digest(original)
    result=dict(passed=True,target=str(TARGET),original_sha256=digest(original),patched_sha256=digest(changed),
        backup=str(backup),package_versions_changed=False,distribution_metadata_101_unchanged=True,
        optional_dependency_installed=False,fake_optional_modules=0,frameworks_GPU_calls=0,native_environment_changed=False,
        comparison_cohort='Isolated101 locked distributions plus declared TRL028/HF550 boolean-availability compatibility source patch; original install receipt remains immutable.',
        runtime_import_qualification=None)
    with receipt.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--proof',action='store_true');mode.add_argument('--inside',action='store_true');args=parser.parse_args()
    if args.inside:apply()
    elif args.proof:print(json.dumps(proof()))
    else:print('{"default_off":true,"frameworks_GPU_Docker_package_calls":0,"patch_applied":false}')
