"""Static upstream eligibility evidence; never import or execute downloaded code."""
import ast
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    receipt = json.loads((HERE / 'receipt.json').read_text())
    for row in receipt['files']:
        source = Path(row['path'])
        assert source.stat().st_size == row['bytes'] and sha(source) == row['sha256']
        target = HERE / 'sources' / row['source']
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(source.read_bytes())
        assert sha(target) == row['sha256']
    sources = HERE / 'sources'
    atoms = ast.parse((sources / 'emmy/compiler/ir/atom.py').read_text())
    registry = next(node.value for node in atoms.body if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name) and node.target.id == 'ATOM_REGISTRY')
    atom = next(value for key, value in zip(registry.keys, registry.values, strict=True)
        if isinstance(key, ast.Constant) and key.value == 'mma_m16n8k16_bf16_f32')
    assert ast.literal_eval(atom.args[1]) == (16, 8, 16)
    assert [item.elts[1].id for item in atom.args[2].elts] == ['BF16', 'BF16', 'F32']
    catalog = ast.parse((sources / 'emmy/compiler/ir/schedule/catalog.py').read_text())
    stages = next(node.value for node in catalog.body if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'STAGE_TRANSPORTS' for t in node.targets))
    assert 'smem-tma' in ast.literal_eval(stages)
    fixture = json.loads((sources / 'tests/compiler/realization/cases/matmul/bf16-mma-sm120.json').read_text())
    assert fixture['compute_cap'] == [12, 0]
    assert fixture['rows'][0]['knobs']['TILE'].startswith('mma_m16n8k16_bf16_f32/')
    assert fixture['rows'][0]['knobs']['STAGE'].endswith('/smem-tma')
    result = dict(passed=True, source_auditor_sha256=sha(Path(__file__)), commit=receipt['commit'],
        files_retained=len(receipt['files']), static_BF16_BF16_FP32_atom=True,
        static_TMA_transport_enumerated=True, upstream_fixture_compiler_executed=False,
        upstream_fixture_FAST_MATH=fixture['rows'][0]['pins']['FAST_MATH'],
        candidate_precision_policy='Original BF16 operands/outputs and FP32 accumulation; fast math disabled. '
            'The upstream FP16-partial/FP32-shadow path changes arithmetic and is not selected.',
        missing='No group32 signed-int4 QAT adapter, original Marlin dequant/layout preservation, '
            'real compilation, actual-hardware support, numerical gate, cache/graph integration or speed established.',
        decision='Investigate precision-preserving TMA staging for the measured projection bottleneck. '
            'Do not install/replace serving or transfer Gemma12B benchmark claims to E2B. Before a GPU '
            'probe, prove original packed-weight/scale layout and compile eligibility; reuse the fixed '
            'represented-input FP64 gates and explicit architecture leases.')
    with (HERE / 'static_eligibility.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, files_retained=result['files_retained'], no_import_or_GPU=True)))
