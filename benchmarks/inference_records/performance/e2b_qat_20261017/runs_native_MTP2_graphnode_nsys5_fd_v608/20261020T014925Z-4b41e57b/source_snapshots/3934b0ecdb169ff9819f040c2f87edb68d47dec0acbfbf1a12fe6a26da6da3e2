"""Prepare the corrected capture from the now independently audited MTP2 best."""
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
    prior = HERE/'prepare_native_current_graphnode_v606.py'
    source = prior.read_text()
    changes = []

    def replace(old, new, count=1):
        global source
        assert source.count(old) == count, (old,source.count(old),count)
        source = source.replace(old,new)
        changes.append([old,new,count])

    replace('v606','v608',source.count('v606'))
    replace('native_current_graphnode_nsys5_fd_v608','native_MTP2_graphnode_nsys5_fd_v608',
            source.count('native_current_graphnode_nsys5_fd_v608'))
    replace('native_prefill32768_graph640_mem97_wm3_fd_v583',
            'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache')
    replace('closed_audit_v583.json','closed_audit_v502_cache.json',2)
    replace('per_gpu_work_v583.json','per_gpu_work_v502_cache.json',2)
    replace('port=22428','port=22434')
    replace('range(22428, 22434)','range(22434, 22440)')
    replace("command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(ROOT / 'benchmarks/training_perf/inference_adk_qat_profile_window.py'),",
            "command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(ROOT / 'benchmarks/training_perf/inference_adk_qat_profile_mtp2.py'),")
    replace('MTP4 standard verifier','MTP2 standard verifier')
    replace('47.57-47.78%','48.66-48.95%')
    replace('This preparation keeps the independently audited four-draft control; reconsider the pending MTP2 closure before GPU admission.',
            'Select the independently audited two-draft current best: its original strict CPU closure and all-six conservation pass. '
            'The separate four-draft preparation606 was never enqueued. Preserve all original matching MTP2 composition/position witnesses and native entry guards.')
    replace("    sources = [Path(__file__),", "    sources = [Path(__file__), "
            "BASE / 'preparation/derive_MTP2_profile_v608.py', "
            "ROOT / 'benchmarks/training_perf/inference_adk_qat_profile_mtp2.py', "
            "ROOT / 'benchmarks/training_perf/test_inference_adk_qat_profile_mtp2.py',")
    inverse = source
    for old,new,count in reversed(changes):
        assert inverse.count(new) == count
        inverse = inverse.replace(new,old)
    assert inverse == prior.read_text()
    ast.parse(source)
    target = HERE/'prepare_native_MTP2_graphnode_v608.py'
    with target.open('x') as stream:stream.write(source)
    with (HERE/'current_best_graphnode_v595/builder_derivation_v608.json').open('x') as stream:
        stream.write(json.dumps(dict(passed=True,source=str(prior),source_sha256=sha(prior),
            target=str(target),target_sha256=sha(target),exact_source_inverse=True,
            changes=changes,matching_MTP2_entry_test_passed=True,GPU_enqueued=False),indent=2)+'\n')
    runpy.run_path(str(target),run_name='__main__')
