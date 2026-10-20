"""Retain the independently closed corrected capture and its practical APC readout."""
import ast
import hashlib
import json
from pathlib import Path
import runpy

ROOT=Path(__file__).resolve().parents[5]
BASE=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
PREP=HERE/'native_MTP2_graphnode_nsys5_fd_v608'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    original=HERE/'retain_failed_profile_v613.py';source=original.read_text();changes=[]
    def replace(old,new):
        global source
        count=source.count(old);assert count>0,old
        source=source.replace(old,new);changes.append([old,new,count])
    replace('native_current_graphnode_nsys5_fd_v597','native_MTP2_graphnode_nsys5_fd_v608')
    begin=source.index("    for version,label,code in [")
    end=source.index('        source=QUEUE/label;',begin)
    replace(source[begin:end],"    for version,label,code in [('611','adk-e2b-qat-MTP2-node-closure-CPU-20261020-v611',0)]:\n")
    replace('        assert target.is_dir()','        target.mkdir()')
    begin=source.index("    failure=read(PREP/'closed_failure_v599.json')")
    end=source.index('    snapshots=',begin)
    replace(source[begin:end],'''    closed=read(PREP/'closed_diagnostic_v608.json')
    assert closed['diagnostic_only'] and closed['original_whole_window_work_valid']
    assert not closed['performance_qualified'] and not closed['quality_qualified']
    run=Path(closed['run'])
    records=[BASE/'runs_native_MTP2_graphnode_nsys5_fd_v608'/run.name]
    indices=[read(record/'episode_evidence_index.json') for record in records]
    attempts=indices[0]['attempts']
    import sys
    sys.path.insert(0,str(ROOT/'benchmarks/training_perf'))
    from inference_adk_prefix_cache_readout import summarize
    hardware=read(records[0]/'hardware_artifact_manifest.json')
    for path in (run/'performance/window.json',run/'performance/server_metrics.jsonl'):
        assert sha(path)==hardware[str(path)]['sha256'] and path.stat().st_size==hardware[str(path)]['bytes']
    window=read(run/'performance/window.json')
    with (run/'performance/server_metrics.jsonl').open() as stream:
        cache=summarize((json.loads(line) for line in stream),window['start_monotonic'],window['end_monotonic'])
    with (PREP/'APC_profile_v618.json').open('x') as stream:
        stream.write(json.dumps(cache,indent=2)+'\\n')
''')
    replace("attempts=failure['retained_attempts']",'attempts=attempts')
    replace('complete_evidence_file_manifest_v613.json','complete_evidence_file_manifest_v618.json')
    replace("scope='Every completed/partial failed-profile inference payload and ordered chunk verified by SHA256/length; '\n              'original strict timing rejection and complete CPU sources/logs retained. No repaired window, '\n              'positive profile qualification, performance or quality claim. Raw traces stay on Alex.'",
            "scope='Every completed/partial corrected-profile inference payload and ordered chunk verified by SHA256/length; '\n              'original successful strict window/work/source/witness audit and CPU sources/logs retained. '\n              'All-six APC-enabled native hit counters pass. Diagnostic only; no performance or quality promotion. Raw traces stay on Alex.'")
    inverse=source
    for old,new,count in reversed(changes):
        assert inverse.count(new)==count,(new,inverse.count(new),count)
        inverse=inverse.replace(new,old)
    assert inverse==original.read_text()
    ast.parse(source)
    target=HERE/'retain_corrected_profile_payload_v618.py'
    with target.open('x') as stream:stream.write(source)
    with (PREP/'payload_derivation_v618.json').open('x') as stream:
        stream.write(json.dumps(dict(passed=True,source=str(original),source_sha256=sha(original),
            target=str(target),target_sha256=sha(target),exact_source_inverse=True,
            changes=changes),indent=2)+'\n')
    runpy.run_path(str(target),run_name='__main__')
