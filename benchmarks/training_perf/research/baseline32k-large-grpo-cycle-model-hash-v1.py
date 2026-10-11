"""Default-off bounded current-stat proof of the original large model bytes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
BASE_SHA = '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'


def identity(path):
    value = path.stat()
    return dict(device=value.st_dev, inode=value.st_ino, size=value.st_size, mtime_ns=value.st_mtime_ns)


def run(output):
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and len(os.sched_getaffinity(0)) == 1
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Bounded180s model hash')))
    signal.alarm(180)
    began = time.monotonic()
    before = identity(MODEL)
    before_stat = dict(before, ctime_ns=MODEL.stat().st_ctime_ns)
    digest = hashlib.sha256()
    read_bytes = 0
    with MODEL.open('rb') as stream:
        while chunk := stream.read(8 * 2**20):
            digest.update(chunk)
            read_bytes += len(chunk)
    actual = digest.hexdigest()
    after = identity(MODEL)
    after_stat = dict(after, ctime_ns=MODEL.stat().st_ctime_ns)
    passed = before_stat == after_stat and read_bytes == before['size'] and actual == BASE_SHA
    result = dict(status='pass' if passed else 'fail', original_full_hash_matches=actual == BASE_SHA,
        sha256=actual, model_path=str(MODEL.resolve()), current_file_identity=after,
        before_file_identity=before, stable_identity=before_stat == after_stat,
        before_stat=before_stat, after_stat=after_stat,
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        checked_at_UTC=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic()-began,
        CPU_affinity=sorted(os.sched_getaffinity(0)), maximum_seconds=180,
        read_buffer_bytes=8*2**20, payload_bytes_read=read_bytes,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        RAM_limit_bytes=512*2**20, GPU_Docker_framework_calls=0,
        scope='Original full checkpoint byte hash and unchanged current stat only; no actor, learner or training-quality qualification.')
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(dict(status=result['status'], seconds=result['seconds'], sha256=actual)))
    assert passed, 'Changed original checkpoint bytes or identity'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        assert args.output is not None
        run(args.output.resolve())
    else:
        print('{"default_off":true,"payload_bytes_read":0,"GPU_Docker_calls":0}')
