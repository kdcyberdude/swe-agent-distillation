"""Reuse exact qualified archive proof on fresh seed5B worker/readout routes."""
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'grpo31_base_epoch_remaining_binder_template_archive_CPU_proof_resume_20261008.py'
SOURCE_SHA = 'e7b83b61fc3ba613b9c7c49bf957c8556df2c4f68579df4d7723e313a0bcdada'


def main():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Frozen qualified archive/source proof changed')
    tree = ast.parse(SOURCE.read_text()); index_seams = 0
    imports = {'grpo31_base_epoch_next_readout_v6_resume_20261008': 'grpo31_base_epoch_remaining_binder_seed5_readout_v7_resume_20261008',
        'grpo31_base_epoch_next_supervisor_v4_resume_20261008': 'grpo31_base_epoch_remaining_binder_seed5_supervisor_v5_resume_20261008'}
    constants = {'service-template-held-v2.json': 'service-template-held-v3.json', '-held-v2': '-held-v3', '-held-v1': '-held-v2',
        '-result-v3': '-result-v4', '-result-v2': '-result-v3',
        'grpo31_seed3_exact_templates_actual_shaped_archive_CPU_proof_v1': 'grpo31_seed5B_known_identity_actual_shaped_archive_CPU_proof_v1'}
    counts = {**{key: 0 for key in imports}, **{key: 0 for key in constants}}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in imports: counts[alias.name] += 1; alias.name = imports[alias.name]
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in constants:
            counts[node.value] += 1; node.value = constants[node.value]
        if isinstance(node, ast.Call) and ast.unparse(node.func) in ('reader.prepared', 'reader.prior.prepared', 'supervisor.prepared'):
            if len(node.args) == 1 and isinstance(node.args[0], ast.Constant) and node.args[0].value == 3:
                node.args[0].value = 5; index_seams += 1
    if index_seams != 3 or set(counts.values()) != {1}: raise ValueError('Exact qualified proof metadata routes changed')
    namespace = {'__name__': '_grpo31_seed5B_qualified_archive_source_proof', '__file__': str(Path(__file__).resolve())}
    exec(compile(ast.fix_missing_locations(tree), str(SOURCE), 'exec'), namespace)
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured): namespace['main']()
    result = json.loads(captured.getvalue())
    result['reused_qualified_proof_source'] = {'path': str(SOURCE), 'sha256': SOURCE_SHA}
    result['archive_route_changes_only'] = {'index_seams': index_seams, 'metadata_seams': counts}
    output = HERE / 'grpo31-base-remaining-seed5-retry-archive-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream: stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'path': str(output), 'sha256': hashlib.sha256(output.read_bytes()).hexdigest(),
        'check_count': result['check_count'], 'resources': result['CPU_resources']}, indent=2))


if __name__ == '__main__': main()
