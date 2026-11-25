"""Prefetch published images for fallbacks, beside the running validator (never stops it).

Pull demand comes only from fallbacks: a SWE-rebench task's published image is checked when its rebuild fails.
This pulls the published image of tasks whose fallback is due (rebuild failed, published image not checked)
and of tasks whose rebuild is running now (build log written in the last 15 minutes, no status row yet), in
order position, so a fallback check starts without waiting for its pull. Bounded by --hold images on / and
--floor-gib + --margin-gib free space on /. Pulls are logged in ENV/pulled.jsonl (prefetch: true), so the
validator treats them as its own; an image whose task has been settled (published image checked, or the
rebuild passed) is removed here if the validator has not removed it.

    nohup nice -n 19 python3 benchmarks/opd/task_env/prefetch.py &
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ENV, image_id, latest_status, pull  # noqa: E402
import build_env  # noqa: E402
import validate  # noqa: E402

LOG = ENV / 'prefetch.jsonl'


def now():
    return datetime.now(timezone.utc).isoformat()


def log(**row):
    with LOG.open('a') as stream:
        stream.write(json.dumps(dict(utc=now(), **row)) + '\n')


def settled(task, row, since):
    """The published image is no longer needed: checked as a fallback, or the rebuild passed, after `since`."""
    return bool(row) and (row.get('checked_at') or '') > since and (row.get('fallback') or row.get('ok'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--order', default='/alex/gemma_swe_artifacts/opd_tasks_20261125/v2/work/train_order_preview.jsonl')
    parser.add_argument('--images', default='/alex/gemma_swe_artifacts/opd_tasks_20261125/v2/candidates.jsonl')
    parser.add_argument('--hold', type=int, default=6, help='prefetched images waiting on / at most')
    parser.add_argument('--pulls', type=int, default=3, help='concurrent prefetch pulls')
    parser.add_argument('--floor-gib', type=float, default=250)
    parser.add_argument('--margin-gib', type=float, default=25)
    args = parser.parse_args()
    kinds = ['published_image', 'openswe_dockerfile', 'none']
    refs = validate.images([Path(args.images)], kinds)
    recipes = build_env.recipes(validate.candidates([Path(args.images)], kinds))
    both = [t for t in validate.order([Path(args.order)]) if t in refs and recipes.get(t, {}).get('recipe') == 'rebench_rebuild']
    held = {}  # task -> (image, utc pulled)
    for line in LOG.read_text().splitlines() if LOG.exists() else []:
        row = json.loads(line)
        if row.get('pulled'):
            held[row['task']] = (row['image'], row['utc'])
        elif row.get('released'):
            held.pop(row['task'], None)
    active = set()
    lock = threading.Lock()

    def fetch(task, image):
        ok, message = pull(image, timeout=1800)
        with lock:
            active.discard(task)
            if ok:
                held[task] = (image, now())
                with (ENV / 'pulled.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(image=image, utc=now(), prefetch=True)) + '\n')
                log(task=task, image=image, pulled=True)
            else:
                log(task=task, image=image, error=message[-200:])

    while True:
        latest = latest_status()
        for task, (image, since) in list(held.items()):
            if settled(task, latest.get(task), since) or not image_id(image):
                if not image_id(image) or subprocess.run(['docker', 'image', 'rm', image],
                                                         capture_output=True).returncode == 0:
                    held.pop(task)
                    log(task=task, image=image, released=True)
        logs = build_env.BUILD / 'logs'
        recent = time.time() - 900
        due = [t for t in both if (r := latest.get(t)) and not r.get('ok') and r.get('pipeline') == 2
               and not r.get('fallback')]
        running = [t for t in both if t not in latest and (logs / f'{t}.log').exists()
                   and (logs / f'{t}.log').stat().st_mtime > recent]
        for task in due + running:
            with lock:
                if len(active) >= args.pulls or len(held) + len(active) >= args.hold:
                    break
                if task in held or task in active or image_id(refs[task]):
                    continue
                if shutil.disk_usage('/').free < (args.floor_gib + args.margin_gib) * 2**30:
                    break
                active.add(task)
            threading.Thread(target=fetch, args=(task, refs[task]), daemon=True).start()
        time.sleep(30)


if __name__ == '__main__':
    main()
