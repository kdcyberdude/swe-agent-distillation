"""Prepare a timer-corrected copy of the immutable current-control diagnostic."""
import ast
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    prior = HERE/'prepare_native_current_graphnode_v597.py'
    source = prior.read_text()
    changes = []

    def replace(old, new, count=1):
        global source
        assert source.count(old) == count, (old, source.count(old), count)
        source = source.replace(old, new)
        changes.append([old,new,count])

    replace('v597', 'v606', source.count('v597'))
    replace('port=22422', 'port=22428')
    replace('range(22422, 22428)', 'range(22428, 22434)')
    replace('capture requested at campaignwarmup+45',
            'capture requested at recorded measurement start+20 by the CPU-tested single-request entry')
    replace('No equivalent current-best node capture is known; recheck queue and shared preparation before admission.',
            'The earlier node capture began7.6378seconds before measurement because the timer preceded collector/fork setup. '
            'It remains warmup-only diagnostic evidence. Correct the trigger using the actual recorded start. '
            'This preparation keeps the independently audited four-draft control; reconsider the pending MTP2 closure before GPU admission.')
    replace("    write(PREP / 'run_spec.json', spec)",
            "    spec['profile_controller_source_sha256'] = sha(ROOT / 'benchmarks/training_perf/inference_adk_qat_run.py')\n"
            "    write(PREP / 'run_spec.json', spec)")
    replace("command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(ROOT / 'benchmarks/training_perf/inference_adk_qat_fd_run.py'),",
            "command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(ROOT / 'benchmarks/training_perf/inference_adk_qat_profile_window.py'),")
    start = source.index('    import os\n    import subprocess\n')
    end = source.index("    fd = BASE / 'preparation/native_prefill32768_mem98_fd_v541'", start)
    replace(source[start:end], '''    reader_prior = BASE / 'preparation/native_current_graphnode_nsys5_fd_v597'
    reader_proof = read(reader_prior / 'CPU_node_reader_admission.json')
    assert reader_proof['passed'] and reader_proof['regressions'] == 8
    assert all(sha(Path(path)) == digest for path,digest in reader_proof['source_sha256'].items())
    for name in ('CPU_node_reader_tests.log', 'CPU_node_reader_admission.json'):
        shutil.copyfile(reader_prior / name, PREP / name)
    timer_proof = BASE / 'preparation/recorded_profile_window_v605/CPU_admission.json'
    assert read(timer_proof)['passed'] and read(timer_proof)['regressions'] == 8
    assert all(sha(Path(path)) == digest for path,digest in read(timer_proof)['source_sha256'].items())
    shutil.copyfile(timer_proof, PREP / 'CPU_profile_window_admission.json')
''')
    replace("    sources = [Path(__file__),", "    sources = [Path(__file__), "
            "BASE / 'preparation/derive_recorded_profile_v606.py', "
            "ROOT / 'benchmarks/training_perf/inference_adk_qat_profile_window.py', "
            "ROOT / 'benchmarks/training_perf/test_inference_adk_qat_profile_window.py', "
            "BASE / 'preparation/recorded_profile_window_v605/CPU_admission.json',")
    inverse = source
    for old,new,count in reversed(changes):
        assert inverse.count(new) == count
        inverse = inverse.replace(new,old)
    assert inverse == prior.read_text()
    ast.parse(source)
    target = HERE/'prepare_native_current_graphnode_v606.py'
    with target.open('x') as stream:stream.write(source)
    proof = dict(passed=True, source=str(prior), source_sha256=sha(prior),
        target=str(target), target_sha256=sha(target), exact_source_inverse=True,
        changes=changes, reader_tests_reused_unchanged=True, GPU_enqueued=False,
        scope='Only corrected profile scheduling entry/spec/provenance, fresh namespaces/ports, '
              'and reuse of unchanged CPU reader tests differ. Original model/native/fork/resource guards remain.')
    with (HERE/'current_best_graphnode_v595/builder_derivation_v606.json').open('x') as stream:
        stream.write(json.dumps(proof,indent=2)+'\n')
    runpy.run_path(str(target),run_name='__main__')
