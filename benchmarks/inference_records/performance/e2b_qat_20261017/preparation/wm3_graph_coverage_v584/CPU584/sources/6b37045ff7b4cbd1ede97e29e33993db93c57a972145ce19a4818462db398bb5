"""Reuse unchanged graph accounting on the newly audited P32768 watermark control."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/wm3_graph_coverage_v584'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream: stream.write(json.dumps(value, indent=2)+'\n')


if __name__ == '__main__':
    prior = BASE/'preparation/graph_coverage_v502_cache'
    old_plan, old_job = read(prior/'plan.json'), read(prior/'job.json')
    control = BASE/'preparation/native_prefill32768_wm3_fd_v502_cache'
    closed = read(control/'closed_audit_wm3_v502_cache.json')
    assert closed['valid_short_screen'] and not any(closed['campaign_preemptions_by_rank'].values())
    run = Path(closed['run'])
    record = BASE/'runs_native_prefill32768_wm3_fd_v502_cache'/run.name
    native = record/'vllm_native.log'
    if not native.exists(): native = record/'vllm_native_recovered.log'
    PREP.mkdir()
    window = PREP/'window_control.json'
    with window.open('xb') as stream: stream.write((run/'performance/window.json').read_bytes())
    assert sha(window) == sha(run/'performance/window.json')
    plan = deepcopy(old_plan)
    sources = {path:digest for path,digest in old_plan['source_sha256'].items()
        if path not in [old_plan['per_gpu_audit'], old_plan['window'], old_plan['native_log']]}
    for path,digest in sources.items(): assert sha(path) == digest, path
    added = [control/'closed_audit_wm3_v502_cache.json', control/'per_gpu_work_wm3_v502_cache.json',
        record/'hardware_artifact_manifest.json', native, window]
    sources.update({str(path):sha(path) for path in added})
    decision = ('CPU1/2GiB/120s, after exclusive GPU583 releases the queue budget. Reuse all '
        'four original graph-compatibility regressions and unchanged native512 accounting '
        'on the independently audited P32768/.95/watermark.03 control. Preserve every rank\'s '
        'original lower/upper useful FLOPs, steps, sampled and prefill totals. Bins classify '
        'admitted token counts only; no committed prefill does not prove every slot is decode '
        'and compatible counts do not prove actual replay. CPU interval unions are not GPU '
        'times or removable idle. No GPU, serving mutation, quality or MFU promotion.')
    plan.update(source_sha256=sources, per_gpu_audit=str(control/'per_gpu_work_wm3_v502_cache.json'),
        window=str(window), native_log=str(native), admitted_ceiling=32768, decision=decision)
    write(PREP/'plan.json', plan)
    (PREP/'README.md').write_text('# Current watermark-control graph coverage\n\n'+decision+'\n')
    local = [Path(__file__), PREP/'plan.json', PREP/'README.md']
    pins = {**sources, **{str(path):sha(path) for path in local}}
    assert all(Path(path).is_relative_to(ROOT) for path in pins)
    job = deepcopy(old_job)
    job.update(label='adk-e2b-qat-wm3-graph-coverage-CPU-20261020-v584', source_sha256=pins,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),
            str(ROOT/'benchmarks/training_perf/inference_adk_graph_coverage_readout.py'),
            '--plan',str(PREP/'plan.json'),'--output','{output}'], decision=decision)
    write(PREP/'job.json', job)
    print(json.dumps(dict(prepared=True, source_pins=len(pins), GPU_enqueued=False)))
