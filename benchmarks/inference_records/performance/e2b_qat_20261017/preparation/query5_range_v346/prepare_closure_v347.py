"""Derive the proven CPU329 auditor with unchanged numerical formulas."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
BASE = HERE.parents[1]
CODE = ROOT / 'benchmarks/training_perf'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    parent = BASE / 'preparation/close_query5_v329.py'
    old_job = read(HERE.parent / 'query5_native_split2_v328/closure_job_v329.json')
    assert old_job['source_sha256'][str(parent)] == sha(parent)
    source = parent.read_text()
    extra = """        elif label in ('mixed_queries64','padded_q5_64_of128'):
            lengths=[n-59+i%60 for i in range(64)]
            counts=[1+i%5 for i in range(64)] if label=='mixed_queries64' else [5]*64
            rows=torch.tensor([r for length,count in zip(lengths,counts,strict=True)
                for r in range(length-count,length)])
            expected=fresh[rows-(n-64)]
            assert row['contexts']==(64 if label=='mixed_queries64' else 128)
            assert row['query_counts']==([1,2,3,4,5] if label=='mixed_queries64' else [0,5])
"""
    replacements = [
        ('query5_native_split2_v328', 'query5_range_v346'),
        ('runs_query5_native_split2_{arch}_v328', 'runs_query5_range_{arch}_v346'),
        ('_v329', '_v347'),
        ("'query5_native_split2'", "'query5_M32'"),
        ("for arch in ('sm120','sm89'):", "for arch in ('sm120',):"),
        ('for c in (64,80,128)]', 'for c in range(64,129)]'),
        ("labels += ['ragged_causal_boundaries','finite_negative_scores']",
         "labels += ['mixed_queries64','padded_q5_64_of128','ragged_causal_boundaries','finite_negative_scores']"),
        ("samples=load_file(output/'sampled_outputs.safetensors')",
         '# Per-case sample files bound reader memory and preserve partials.'),
        ("        label=row['label']", "        label=row['label']\n"
         "        samples=load_file(output/('sampled_'+label+'.safetensors'))"),
        ("        elif label=='ragged_causal_boundaries':", extra + "        elif label=='ragged_causal_boundaries':"),
        ("assert result['sampled_outputs_sha256']==sha(output/'sampled_outputs.safetensors')",
         "assert result['sampled_output_files']=={p.name:sha(p) for p in sorted(output.glob('sampled_*.safetensors'))}"),
        ('len(cases)==9', 'len(cases)==73'),
        ("if path.name=='sampled_outputs.safetensors':", "if path.name.startswith('sampled_'):"),
        ("if (raw/'sampled_outputs.safetensors').exists() and", "if any(raw.glob('sampled_*.safetensors')) and"),
        ("['docker','run','--rm','--pull=never','--network=none'",
         "['docker','run','--rm','--pull=never','--runtime=runc','--network=none'"),
        ("'--env','CUDA_VISIBLE_DEVICES=','--env','PYTHONPATH=/code'",
         "'--env','CUDA_VISIBLE_DEVICES=','--env','NVIDIA_VISIBLE_DEVICES=void','--env','PYTHONPATH=/code'"),
    ]
    derived, edits = source, []
    for before, after in replacements:
        count = derived.count(before)
        if not count:
            raise ValueError('CPU range derivation anchor missing: ' + before)
        derived = derived.replace(before, after)
        edits.append(dict(before=before, after=after, count=count))
    restored = derived
    for row in reversed(edits):
        assert restored.count(row['after']) == row['count'], row['before']
        restored = restored.replace(row['after'], row['before'])
    assert restored == source
    ast.parse(derived)
    target = BASE / 'preparation/close_query5_range_v347.py'
    with target.open('x') as stream:
        stream.write(derived)
    proof = HERE / 'closure_derivation_v347.json'
    write(proof, dict(passed=True, parent=str(parent), parent_sha256=sha(parent),
        derived_sha256=sha(target), exact_inverse=True, edits=edits,
        scope='Same CPU329 FP64, metric formulas, fixed thresholds, bit diagnostics and median '
            'recalculation. One architecture,73cases, per-case loading/export and added mixed/padded '
            'expected rows only. No GPU execution or numerical result is claimed by derivation.'))
    result = subprocess.run([str(ROOT / 'benchmarks/.venv/bin/python'),
        str(CODE / 'inference_adk_qat_query5_range_closure.py'), '--help'],
        text=True, capture_output=True, check=True, timeout=15)
    imported = HERE / 'closure_import_v347.json'
    write(imported, dict(passed=True, stdout=result.stdout, stderr=result.stderr,
        scope='Actual host import/CLI and AST only; CPU numerical worker unrun.'))
    gpu_job = read(HERE / 'sm120_job.json')
    paths = {Path(path) for path in old_job['source_sha256']} | {Path(path) for path in gpu_job['source_sha256']}
    paths.update([Path(__file__), target, proof, imported, HERE / 'sm120_job.json',
        CODE / 'inference_adk_qat_query5_range_closure.py'])
    pins = {str(path): sha(path) for path in paths}
    job = dict(old_job, label='adk-e2b-qat-query5-range-closure-CPU-20261019-v347',
        command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(CODE / 'inference_adk_qat_query5_range_closure.py'), '--output', '{output}'],
        source_sha256=pins,
        decision='Only after GPU346 is terminal: retain its full outcome/partials/source snapshots first. '
            'Reuse proven CPU329 retention and fresh original BF16/all-valid-KV FP64 formulas, with all '
            'unchanged error/bit/timing gates for73cases. Per-case samples stay below64MiB; original '
            'tensor bytes/modes and FP64 references remain intact.1CPU/5GiB/900s whole; pinned CPU '
            'image/runc/noGPU/noNetwork/1CPU4GiB300s numeric worker. Numerical pass and per-count '
            'graph ratio>=1.10in BOTH cache states shortlist further guarded model work only; '
            'no serving, ADK MFU,600s or task-quality promotion.')
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(job)
    write(HERE / 'closure_job_v347.json', job)
    print(json.dumps(dict(prepared=True, exact_inverse=True, source_pins=len(pins), enqueued=False)))
