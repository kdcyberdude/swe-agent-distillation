"""Bind the unchanged shared-Git/descriptor campaign to witnessed native MTP2."""
import argparse
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from inference_adk_qat_fd_run import admit


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def validate_joint(spec):
    path = Path(spec['joint_MTP2_M32_witness'])
    source = Path(spec['joint_MTP2_M32_closure_source'])
    expected = spec['joint_MTP2_M32_closure_sha256']
    if sha(path)!=spec['joint_MTP2_M32_witness_sha256'] or sha(source)!=expected:
        raise ValueError('Matching two-draft composition witness/source changed')
    proof = json.loads(path.read_text())
    rows = proof.get('per_architecture',[])
    if (proof.get('joint_MTP2_M32_witness_passed') is not True or len(rows)!=2
            or {row['architecture'] for row in rows}!={'sm120','sm89'}):
        raise ValueError('Require both independently closed native MTP2/current-M32 witnesses')
    for row in rows:
        comparison = row.get('fresh_comparison') or {}
        cases = comparison.get('cases',[])
        reconciliation = row.get('fresh_reconciliation') or {}
        if (row.get('joint_MTP2_M32_witness_passed') is not True
                or row.get('closure_source_sha256')!=expected
                or comparison.get('passed') is not True or len(cases)!=5
                or not all(case.get('passed') is True for case in cases)
                or reconciliation.get('completed_requests')!=10):
            raise ValueError('Require original emitted-ID/stop and ten-response target-accounting gates')


def native_entry_tree(expected):
    path = Path(__file__).with_name('inference_adk_qat_shared_git_adk.py')
    if sha(path)!=expected:
        raise ValueError('Original shared-Git entry source changed')
    tree = ast.parse(path.read_text())
    original = deepcopy(tree)
    calls = [node for node in ast.walk(tree) if isinstance(node,ast.Call)
             and isinstance(node.func,ast.Name) and node.func.id=='main']
    if len(calls)!=1 or len(calls[0].keywords)!=1:
        raise ValueError('Original native draft binding changed')
    argument = calls[0].keywords[0]
    if argument.arg!='draft_tokens' or not isinstance(argument.value,ast.Constant) or argument.value.value!=4:
        raise ValueError('Require the exact original native four-draft call site')
    argument.value = ast.Constant(2)
    derived = deepcopy(ast.fix_missing_locations(tree))
    argument.value = ast.Constant(4)
    if ast.dump(tree,include_attributes=False)!=ast.dump(original,include_attributes=False):
        raise ValueError('Undeclared shared-Git entry change')
    return derived,path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    validate_joint(spec)
    tree,path = native_entry_tree(spec['shared_git_entry_source_sha256'])
    proof = admit(spec)
    with (args.output.parent/'descriptor_admission.json').open('x') as stream:
        stream.write(json.dumps(proof,indent=2)+'\n')
    binding = dict(original_source=str(path),original_source_sha256=sha(path),
        selected_native_draft_tokens=2,exact_original_AST_inverse=True,
        matching_joint_witness_verified=True,descriptor_admit_function_reused=True,
        scope='Only the native caller argument4->2 changes. Original shared-Git/pip seed gates '
              'and native validate_inputs(...,draft_tokens=2) remain; no native source or guard mutation.')
    with (args.output.parent/'native_entry_binding.json').open('x') as stream:
        stream.write(json.dumps(binding,indent=2)+'\n')
    exec(compile(tree,'<pinned-shared-Git-native-MTP2-entry>','exec'),
         dict(__name__='__main__',__file__=str(path)))


if __name__ == '__main__':
    main()
