"""CPU-only independent final held-packet pin, route and rejection audit."""
import argparse
import ast
import copy
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
PREFIX = 'e2b_sft_AV_current_bandwidth_resume_20261008'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Final CPU packet120s cap')))
    signal.alarm(120)
    assert len(os.sched_getaffinity(0)) == 1 and not os.environ.get('CUDA_VISIBLE_DEVICES')
    import e2b_sft_AV_current_bandwidth_resume_20261008_controller as controller
    import e2b_sft_AV_current_bandwidth_resume_20261008_controller_v2 as route
    import e2b_sft_AV_current_bandwidth_resume_20261008_readout_v2 as reader_route
    import gpu_queue
    checks = []
    def check(value, label):
        if not value:
            raise AssertionError(label)
        checks.append(label)
    ready_path = HERE / (PREFIX + '-packet-ready-v2.json')
    ready = json.loads(ready_path.read_text())
    prep = json.loads(Path(ready['GPU_preparation']['path']).read_text())
    cpu = json.loads(Path(ready['CPU_preparation']['path']).read_text())
    manifest = json.loads(Path(ready['manifest_preparation']['path']).read_text())
    proof = json.loads(Path(ready['CPU_proof']['path']).read_text())
    for pin in ('GPU_preparation', 'CPU_preparation', 'manifest_preparation', 'CPU_proof'):
        check(controller.base.sha(ready[pin]['path']) == ready[pin]['sha256'], 'Packet pin: ' + pin)
    for name, digest in prep['source_sha256'].items():
        check(Path(name).is_absolute() and Path(name).is_relative_to(controller.ROOT)
              and controller.base.sha(name) == digest, 'Absolute local source pin: ' + str(Path(name).relative_to(controller.ROOT)))
    check(proof['status'] == 'PASS' and proof['check_count'] == 216, 'Retained source/fixture216 proof')
    check(cpu['GPU_preparation'] == ready['GPU_preparation'], 'CPU exact GPU preparation pin')
    check(manifest['source_sha256'] == cpu['source_sha256']
          == {**prep['source_sha256'], ready['GPU_preparation']['path']: ready['GPU_preparation']['sha256']}, 'Held source closures exact')
    check(manifest['dispatch_allowed'] is False and prep['dispatch_admitted'] is False and cpu['dispatch_admitted'] is False, 'Held dispatch remains false')
    for key, value in prep['resources'].items():
        check(manifest[key] == value, 'Manifest resource: ' + key)
    check(prep['PM']['collection_rss_bytes_max'] + prep['PM']['native_training_rss_bytes_max'] == 208 * 2**30,
          'Observed collection plus native RSS maximum208GiB')
    check(not any(name.endswith('README.md') or 'optimization-stage-status' in name or 'four-recipe-headroom' in name
                  for name in prep['source_sha256']), 'Root reporting documents excluded')
    check(gpu_queue.validate(manifest) == manifest, 'Actual gpu_queue validation accepts held absolute source/resource/entry contract')
    review = dict(path='/root/synthetic-review', sha256='1' * 64)
    actual = copy.deepcopy(prep)
    actual.update(default_off=False, dispatch_admitted=True, hold_reason=None, root_source_admission=review)
    actual['source_sha256'][review['path']] = review['sha256']
    controller.plan_contract(prep, actual)
    check(True, 'Original protected-plan contract accepts exactly sole source-archived root review addition')
    for key in ('sft_arguments', 'resources', 'PM', 'job_label', 'uuids', 'rank_adapter', 'repeatability'):
        changed = copy.deepcopy(actual)
        changed[key] = 'changed'
        try:
            controller.plan_contract(prep, changed)
        except (ValueError, KeyError, TypeError):
            check(True, 'Protected-plan rejects changed: ' + key)
        else:
            raise AssertionError(key)
    old_main = controller.main
    check(route.prepared() is old_main and controller.PREP == route.PREP and controller.ADMITTED == route.ADMITTED
          and controller.__file__ == str(Path(route.__file__).resolve()), 'Controller facade retains exact original main function, routes metadata only')
    old_reader_main = reader_route.prior.main
    check(reader_route.prepared() is old_reader_main and reader_route.prior.PREP == route.PREP
          and reader_route.prior.ADMITTED == route.ADMITTED
          and str(reader_route.prior.CPU_ADMITTED) == ready['exact_root_cpu_plan_path'],
          'Reader facade retains exact original main function and routes metadata only')
    for entry in (prep['controller'], prep['rank_adapter'], prep['reader']):
        completed = subprocess.run([sys.executable, entry], capture_output=True, text=True, check=True, timeout=20)
        value = json.loads(completed.stdout)
        check(value['status'] == 'DEFAULT_OFF' and value['GPU_calls'] == 0 and value['framework_imports'] == 0,
              'Actual default-off route: ' + Path(entry).name)
    check(not any(name == 'torch' or name.startswith('torch.') for name in sys.modules), 'Final audit imports no Torch')
    for entry in (prep['controller'], prep['reader']):
        ast.parse(Path(entry).read_text())
        check(True, 'Routing facade AST: ' + Path(entry).name)
    report = dict(schema='e2b_selected_AV_all6_PM_final_packet_audit_v2', status='PASS', checks=checks,
        check_count=len(checks), source_sha256={str(Path(__file__).resolve()): controller.base.sha(__file__)},
        GPU_calls=0, PM_calls=0, framework_imports=0, dispatch_allowed=False,
        packet_ready=dict(path=str(ready_path), sha256=controller.base.sha(ready_path)),
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), wall_seconds=time.monotonic() - began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, AS_bytes_max=2 * 2**30))
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    signal.alarm(0)
    print(json.dumps(dict(status='PASS', checks=len(checks), seconds=report['CPU_resources']['wall_seconds'],
        sources=len(prep['source_sha256']), ready_sha256=controller.base.sha(ready_path), audit_sha256=controller.base.sha(args.output))))


if __name__ == '__main__':
    main()
