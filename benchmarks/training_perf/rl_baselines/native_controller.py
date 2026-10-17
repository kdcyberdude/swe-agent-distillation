"""Host six-rank QAT runtime; exclusive queue leases and bounded process group."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from common import sha, write

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gpu_queue import UUIDS
from telemetry import Sampler


def owned_processes(parent):
    """Torchrun creates new rank sessions, so ownership follows parentage."""
    raw = subprocess.check_output(['ps', '-eo', 'pid,ppid,rss', '--no-headers'], text=True, timeout=10)
    rows = {int(pid): (int(ppid), int(rss)*1024) for pid, ppid, rss in (line.split() for line in raw.splitlines())}
    owned = {parent}
    while True:
        children = {pid for pid, (ppid, _) in rows.items() if ppid in owned}
        if children <= owned:
            break
        owned.update(children)
    return {pid: rows[pid][1] for pid in owned if pid in rows}


def run(plan, output):
    output.mkdir(parents=True, exist_ok=False)
    result = dict(name=plan['name'], passed=False, closed=False, runtime='existing benchmark QAT environment')
    process = sampler = counters = None
    try:
        until = time.monotonic()+5
        while not (output.parent / 'launch.json').exists() and time.monotonic() < until:
            time.sleep(.02)
        launch = json.loads((output.parent / 'launch.json').read_text())
        if launch['pid'] != os.getpid() or launch['uuids'] != UUIDS or launch['gpus'] != list(range(6)):
            raise ValueError('Canonical six-GPU ingress required')
        for path, digest in plan['sources'].items():
            if sha(path) != digest:
                raise ValueError('Pinned source changed')
        durable = output / 'consumer'; durable.mkdir()
        for name in ('cache', 'tmp'):
            (durable / name).mkdir()
        environment = dict(os.environ, RL_BASELINE_REPO_ROOT=str(ROOT), RL_BASELINE_OUTPUT_ROOT=str(durable),
            HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TMPDIR=str(durable / 'tmp'),
            TORCHINDUCTOR_COMPILE_THREADS='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
            NCCL_P2P_DISABLE='1', NCCL_IB_DISABLE='1', TOKENIZERS_PARALLELISM='false')
        command = [str(ROOT / 'benchmarks/.venv/bin/python'), '-B', '-m', 'torch.distributed.run',
            '--nnodes=1', '--nproc-per-node=6', '--rdzv-backend=static', '--master-addr=127.0.0.1',
            '--master-port=29723', '--max-restarts=0', '--monitor-interval=1', '--',
            str(Path(plan['source_dir']) / plan['worker']), '--plan', plan['plan_path'], '--output', str(durable / 'run')]
        sampler = Sampler(output / 'telemetry.csv', UUIDS)
        spec = importlib.util.spec_from_file_location('qat_byte_sampler', plan['byte_sampler'])
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        # Preserve the collector's foreign-owner check; host torchrun replaces
        # the Docker PID inventory with this exact owned process group.
        original_allowed = module.allowed_owners
        def allowed_owners(_):
            owned = owned_processes(process.pid)
            import xml.etree.ElementTree as XML
            document = XML.fromstring(subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True, timeout=10))
            allowed = set(owned)
            for i, gpu in enumerate(document.findall('gpu')[:6]):
                if gpu.findtext('uuid') != UUIDS[i]:
                    raise ValueError('GPU UUID inventory changed')
                for entry in gpu.findall('processes/process_info'):
                    pid = int(entry.findtext('pid'))
                    if entry.findtext('type') == 'G':
                        allowed.add(pid)
                    elif pid not in owned:
                        raise ValueError('Foreign compute owner on QAT reservation')
            return sorted(allowed)
        module.allowed_owners = allowed_owners
        counters = module.start_counter_host(durable, output, None, result, dict(queue_label=plan['label']))
        begun = time.monotonic()
        with (output / 'consumer.log').open('x') as log:
            process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
            while process.poll() is None:
                if time.monotonic()-begun > plan['worker_seconds']:
                    raise TimeoutError('Bounded native QAT worker')
                rss=sum(owned_processes(process.pid).values())
                result['peak_owned_RSS_bytes']=max(result.get('peak_owned_RSS_bytes',0),rss)
                if rss > plan.get('host_ram_gib', 180) * 2**30:
                    raise MemoryError('Native QAT host RSS budget')
                counters.poll()
                time.sleep(.5)
        result['exit_code'] = process.returncode
        ranks = [json.loads((durable / 'run' / ('rank'+str(i)) / 'result.json').read_text()) for i in range(6)]
        result['passed'] = process.returncode == 0 and all(r['passed'] and r['closed'] for r in ranks)
        result['ranks'] = [dict(rank=r['rank'], passed=r['passed'], error=r.get('error')) for r in ranks]
        module.allowed_owners = original_allowed
    except BaseException as error:
        result.update(error=type(error).__name__ + ': ' + str(error), traceback=traceback.format_exc())
        write(output / 'controller-error.json', result)
    finally:
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired as error:
                    result.update(passed=False,cleanup_error=str(error))
        if counters:
            try:
                counters.close()
            except BaseException as error:
                result.update(passed=False, counter_error=str(error))
        if sampler:
            try:
                sampler.close()
            except BaseException as error:
                result.update(passed=False,telemetry_cleanup_error=str(error))
        result['closed'] = True
        write(output / 'controller.json', result)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text()), args.output.resolve()))
