"""Retain the completed V267 MTP profile closure and verify its copied bytes."""
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    recipe = json.loads((HERE/'mtp_uni_nsys_v261/closure_job_v267.json').read_text())
    record = BASE/'runs_MTP_profile_closure_CPU_v267'
    retain = runpy.run_path(str(HERE/'close_native_screens_v240.py'))['retain']
    count, receipt = retain(recipe['label'], record)
    original = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/recipe['label']
    pairs = [(original/name, record/name) for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt')]
    pairs += [(p, record/'source_snapshots'/p.relative_to(original/'sources'))
              for p in (original/'sources').rglob('*') if p.is_file()]
    pairs += [(p, record/'worker'/p.relative_to(original/'worker'))
              for p in (original/'worker').rglob('*') if p.is_file()]
    copied = []
    for source, target in pairs:
        digest = sha(source)
        assert target.stat().st_size == source.stat().st_size and sha(target) == digest
        copied.append(dict(source=str(source), copy=str(target), bytes=source.stat().st_size, sha256=digest))
    closed = json.loads((HERE/'mtp_uni_nsys_v261/closed_audit.json').read_text())
    result = dict(passed=True, source_pins_verified=count, receipt=receipt,
        files=copied, closure_sha256=sha(HERE/'mtp_uni_nsys_v261/closed_audit.json'),
        native_MTP_all_six_ranks=closed['native_speculation_counter_evidence']['all_six_ranks_exercised'],
        measured_short_screen_valid=closed['valid_short_screen'], whole_campaign_clean=False,
        scope='Byte-exact closed CPU queue/source/worker retention. V261 has one retained warm-up context failure; '
              'its120s measured window is clean. No sustained50%, accuracy or causal speedup qualification.')
    with (record/'closed_audit.json').open('x') as stream:
        stream.write(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(passed=True, source_pins=count, files=len(copied), CPU_seconds=receipt['wall_seconds'])))
