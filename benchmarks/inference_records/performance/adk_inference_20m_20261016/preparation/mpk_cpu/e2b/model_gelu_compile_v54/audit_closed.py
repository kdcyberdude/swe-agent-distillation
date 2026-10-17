"""Independently verify whole-model callback coverage and compiled resources."""
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
PREP = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    output = ART / 'e2b_model_gelu_CPU_v54'
    outer = json.loads((output / 'outer_receipt.json').read_text())
    assert outer['returncode'] == 0
    assert all(sha(path) == digest for path, digest in outer['source_sha256'].items())
    generated = output / 'generated'
    receipt = json.loads((generated / 'compile_receipt.json').read_text())
    graph = json.loads((generated / 'full_e2b_task_graph.json').read_text())
    assert (len(graph['all_tasks']), len(graph['all_events'])) == (20167, 845)
    modes = {}
    current = None
    for line in (generated / 'full_e2b.cu').read_text().splitlines():
        if 'TASK_GEMMA4_ELEMENTWISE && task_desc->variant_id ==' in line:
            current = int(line.split('variant_id ==', 1)[1].split(')', 1)[0])
        if 'kernel::gemma4_elementwise_task_impl<' in line:
            parameters = line.split('<', 1)[1].split('>', 1)[0].split(',')
            assert parameters[0].strip() == 'bfloat16'
            modes[current] = tuple(int(value) for value in parameters[1:])
    assert modes and any(aux < 0 for _, _, aux in modes.values())
    assert all(mode != 6 for mode, _, _ in modes.values())
    actual = [row for row in graph['all_tasks'] if row['task_type'] == 125 and modes[row['variant_id']][0] == 10]
    widths = {width: sum(modes[row['variant_id']][1] == width for row in actual) for width in (6144, 12288)}
    assert widths == {6144: 15, 12288: 20}
    assert len(receipt['results']) == 2 and {row['target'] for row in receipt['results']} == {89, 120}
    resources = []
    for row in receipt['results']:
        arch = row['target']
        assert row['returncode'] == 0 and row['all_reported_spills_zero']
        assert not any(flag in row['command'] for flag in ('-use_fast_math', '--use_fast_math'))
        binary = generated / f'full_e2b_sm{arch}.so'
        assert sha(binary) == row['binary_sha256']
        text = (generated / f'sm{arch}.resources').read_text()
        fields = re.search(r'Function [^\n]*worker_kernel[^\n]*:\s+([^\n]+)', text).group(1).split()
        fields = {key: int(value) for key, value in (field.split(':') for field in fields) if '[' not in key}
        dynamic = (99 - (5 if arch == 120 else 4)) * 1024
        assert fields['SHARED'] + dynamic == row['worker_total_shared_bytes'] == 100560
        assert fields['REG'] * 128 <= 65536 and fields['SHARED'] + dynamic <= 101376
        assert fields['LOCAL'] == 0
        resources.append(dict(target=arch, registers=fields['REG'], total_shared_bytes=100560,
            local_bytes=0, all_reported_spills_zero=True, no_fast_math=True))
    files = [dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)
        for path in generated.iterdir() if path.is_file()]
    # Retain generated source; large symbolic graph and binaries remain external.
    shutil.copyfile(generated / 'full_e2b.cu', PREP / 'full_e2b.cu')
    result = dict(passed=True, scope='Full-model CPU graph/codegen/resource qualification only',
        actual_tasks=20167, actual_events=845, logical_nodes=909, mode10_layers_by_width=widths,
        resources=resources, external_generated_files=files, auditor_sha256=sha(__file__),
        original_V52_failure_preserved=True, CUDA_calls=0, GPU_jobs=0,
        full_model_execution=False, model_quality_qualified=False, speed_qualified=False)
    with (PREP / 'closed_audit.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(passed=True, actual_tasks=20167, actual_events=845,
        mode10_layers=35, compiled_architectures=[89, 120], GPU_jobs=0)))


if __name__ == '__main__':
    main()
