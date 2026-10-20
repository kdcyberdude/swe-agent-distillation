"""Admit only witnessed native MTP1 through the original shared-Git campaign."""
import argparse
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import runpy
import sys

from inference_adk_qat_fd_run import admit


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def validate_joint(spec):
    path=Path(spec['joint_MTP1_M32_witness'])
    source=Path(spec['joint_MTP1_M32_closure_source'])
    expected=spec['joint_MTP1_M32_closure_sha256']
    if sha(path)!=spec['joint_MTP1_M32_witness_sha256'] or sha(source)!=expected:
        raise ValueError('Matching one-draft composition witness/source changed')
    proof=json.loads(path.read_text());rows=proof.get('per_architecture',[])
    if (proof.get('joint_MTP1_M32_witness_passed') is not True or len(rows)!=2
            or {row['architecture'] for row in rows}!={'sm120','sm89'}):
        raise ValueError('Require both independently closed native MTP1/M32 witnesses')
    for row in rows:
        comparison=row.get('fresh_comparison') or {};cases=comparison.get('cases',[])
        accounting=row.get('fresh_reconciliation') or {};receipt=row.get('original_receipt') or {}
        if (row.get('joint_MTP1_M32_witness_passed') is not True
                or row.get('closure_source_sha256')!=expected
                or comparison.get('passed') is not True or len(cases)!=5
                or not all(case.get('passed') is True for case in cases)
                or accounting.get('completed_requests')!=10
                or receipt.get('exit_code')!=0 or receipt.get('reason')!='completed'
                or receipt.get('timed_out') is not False or receipt.get('resource_violation')):
            raise ValueError('Require original five-case outputs/stops, ten-response positions and successful native1 receipts')


def validate_inputs(spec):
    # Both native and M32 phases are independently reconciled at one draft.
    # This matching proof includes the native five-response position control.
    validate_joint(spec)
    assistant=spec['assistant']
    if assistant['revision']!='2d874ef7d29f9a30599a1e4b3c1cbc9595f005df' or len(assistant['files'])!=6:
        raise ValueError('Require the verified public BF16 Gemma4 E2B assistant')
    for row in assistant['files']:
        path=Path(assistant['directory'])/row['name']
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Immutable MTP assistant changed')
    flags=json.loads((Path(spec['prepared'])/'run-config.json').read_text())['vllm_extra_args']
    expected=dict(method='mtp',model='/assistant',num_speculative_tokens=1,
                  quantization=None,rejection_sample_method='standard')
    if (flags.count('--speculative-config')!=1
            or json.loads(flags[flags.index('--speculative-config')+1])!=expected
            or flags[flags.index('--scheduler-cls')+1]!='inference_adk_qat_mtp1_scheduler.Mtp1ObservedScheduler'
            or spec['step_observer_source']!='inference_adk_qat_mtp1_scheduler.py'):
        raise ValueError('Require native MTP1/standard verification and its qualified target-work observer')


def native_entry_tree(expected):
    path=Path(__file__).with_name('inference_adk_qat_shared_git_adk.py')
    if sha(path)!=expected:raise ValueError('Original shared-Git entry source changed')
    tree=ast.parse(path.read_text());original=deepcopy(tree)
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='main']
    imports=[n for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)
             and n.module=='inference_adk_qat_mtp_adk']
    if len(calls)!=1 or len(calls[0].keywords)!=1 or len(imports)!=1:
        raise ValueError('Original native draft entry changed')
    argument=calls[0].keywords[0]
    if (argument.arg!='draft_tokens' or not isinstance(argument.value,ast.Constant) or argument.value.value!=4
            or len(imports[0].names)!=1 or imports[0].names[0].name!='main' or imports[0].names[0].asname is not None):
        raise ValueError('Require the exact original native import and four-draft call')
    argument.value=ast.Constant(1);imports[0].module='inference_adk_qat_mtp1_adk'
    derived=deepcopy(ast.fix_missing_locations(tree))
    argument.value=ast.Constant(4);imports[0].module='inference_adk_qat_mtp_adk'
    if ast.dump(tree,include_attributes=False)!=ast.dump(original,include_attributes=False):
        raise ValueError('Undeclared shared-Git source change')
    return derived,path


def main(*,draft_tokens=1):
    if type(draft_tokens) is not int or draft_tokens!=1:
        raise ValueError('This entry admits only one native MTP draft')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();validate_inputs(json.loads(args.spec.read_text()))
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import retain_inference
    if 'actor_stderr.log' not in retain_inference.FILES:
        retain_inference.FILES+=('actor_stderr.log',)
    runpy.run_module('inference_adk_qat_fork_run',run_name='__main__')


def entry():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();spec=json.loads(args.spec.read_text());validate_joint(spec)
    tree,path=native_entry_tree(spec['shared_git_entry_source_sha256'])
    proof=admit(spec)
    with (args.output.parent/'descriptor_admission.json').open('x') as stream:
        stream.write(json.dumps(proof,indent=2)+'\n')
    binding=dict(original_source=str(path),original_source_sha256=sha(path),selected_native_draft_tokens=1,
        exact_original_AST_inverse=True,matching_joint_witness_verified=True,descriptor_admit_function_reused=True,
        native_entry_import='inference_adk_qat_mtp1_adk.main',native_one_draft_entry_source_sha256=sha(Path(__file__)),
        scope='Only original native import and draft caller4->1 differ. Original shared-Git/pip seed gates, '
              'fork campaign and descriptor function remain. Fresh native/M32 output/stop and ten-response '
              'committed-position proof on both architectures is mandatory; no quality or performance promotion.')
    with (args.output.parent/'native_entry_binding.json').open('x') as stream:
        stream.write(json.dumps(binding,indent=2)+'\n')
    exec(compile(tree,'<pinned-shared-Git-native-MTP1-entry>','exec'),dict(__name__='__main__',__file__=str(path)))


if __name__=='__main__':entry()
