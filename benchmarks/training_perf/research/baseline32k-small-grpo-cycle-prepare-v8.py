"""Retain the live v1 snapshot dependency in the unadmitted task43 packet."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

prior = __import__('baseline32k-small-grpo-cycle-prepare-v7')
HERE, PREFIX, ref = prior.HERE, prior.PREFIX, prior.ref


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    if parser.parse_args().prepare:
        began = time.monotonic()
        original = HERE/(PREFIX+'preparation-v7.json')
        prep = json.loads(original.read_text())
        assert prep['default_off'] and not prep['dispatch_allowed']
        additions = [original, Path(__file__).resolve(), HERE/(PREFIX+'admit-v8.py'),
            HERE/'baseline32k-small-grpo-task43-binder-v1.py']
        sources = {**prep['source_sha256'], **{str(p):ref(p)['sha256'] for p in additions}}
        size = 0
        for path, digest in sources.items():
            before = Path(path).stat(); actual = ref(path); after = Path(path).stat()
            assert all(getattr(before, key) == getattr(after, key)
                for key in ('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns'))
            assert actual['sha256'] == digest, path
            size += actual['bytes']
            assert size < 2**30 and time.monotonic()-began < 120
        content = json.loads(Path(prep['current_content']['path']).read_text())
        assert content['current_boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        for key in ('model','adapter'):
            row = content[key]; stat = Path(row['path']).stat()
            assert [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns] == row['stat']
        prep.update(source_sha256=sources, held_predecessor=ref(original),
            logical_cycle_id='baseline32k_small_TRAIN43_K6_20261011_v8',
            created_UTC=datetime.now(timezone.utc).isoformat(),
            source_preparation_revision='Metadata8 retains binder-v1 required by immutable binder-v2/native task gates; actual entry/learner/launcher7 unchanged.',
            source_read_cost=dict(bytes_read=size, seconds=time.monotonic()-began,
                CPU_affinity=sorted(os.sched_getaffinity(0)), limit_bytes=2**30,
                model_payload_reads=0, model_adapter_stat_join_passed=True,
                GPU_Docker_framework_calls=0, retained_full_content_authority_reused=True))
        output = HERE/(PREFIX+'preparation-v8.json')
        with output.open('x') as stream:
            json.dump(prep,stream,indent=2,allow_nan=False); stream.write('\n')
        print(json.dumps(dict(preparation=ref(output), source_count=len(sources), read_bytes=size)))
    else:
        print('{"default_off":true,"GPU_calls":0}')
