"""Frozen controlled panel bindings; importing this file performs no operations."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import qatservicev90_eval_parent_support_v1 as p

PLAN = LAB / 'reports/controlled_resum_4090_ordered_panel_CPU_plan_v1.json'
PLAN_SHA = 'ffe6c4f34a76c8be5152ab216b20cb694fa213757597e1ee6191d34316dd3cc4'
ACTOR = LAB / 'experiments/CONTROLLEDRESUM4090ACTOR1'
PANEL = LAB / 'experiments/CONTROLLEDRESUM4090PANEL1'
ACTOR_UNIT = 'grpo-lab-controlledresum4090actor1.service'
PANEL_UNIT = 'grpo-lab-controlledresum4090panel1.service'
TMP = Path('/tmp') / ('cr4090a1-' + str(os.getuid()))


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def sources():
    require(digest(PLAN) == PLAN_SHA, 'Frozen ordered panel changed')
    data = load(PLAN)
    require([x['task_number'] for x in data['selection']['eligible_order']] == [3, 4, 8, 19, 30, 2], 'Fixed eligible order differs')
    pins = dict(data['source_sha256'])
    for name, expected in pins.items():
        require(digest(ROOT / name) == expected, 'Source changed: ' + name)
    proof = load(ROOT / data['actor']['reused_checkpoint_proof']['path'])
    file = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    stat = file.stat()
    require(not file.is_symlink() and all(proof.get(k) == v for k, v in {
        'device': stat.st_dev, 'inode': stat.st_ino, 'size_bytes': stat.st_size,
        'mtime_ns': stat.st_mtime_ns}.items()), 'Reused checkpoint byte proof identity differs')
    pins[str(PLAN.relative_to(ROOT))] = PLAN_SHA
    return data, pins


def owner_gate(path, unit):
    directory = Path(path).parent
    deadline = time.monotonic() + 40
    while not (directory / 'parent_owned_v1.json').exists() and time.monotonic() < deadline:
        time.sleep(.1)
    owner = load(directory / 'parent_owned_v1.json')
    command = [x.decode() for x in Path('/proc/self/cmdline').read_bytes().split(b'\0') if x]
    cgroups = [x.split(':', 2)[-1] for x in Path('/proc/self/cgroup').read_text().splitlines()]
    ticks = int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])
    require(owner['unit'] == unit and owner['main_pid'] == os.getpid()
        and owner['main_start_ticks'] == ticks
        and owner['invocation_id'] == os.environ.get('INVOCATION_ID')
        and owner['control_group'] in cgroups and unit in Path(owner['control_group']).parts
        and command in owner['allowed_cmdlines'], 'Exact root-owned invocation required')
    admission = load(directory / 'parent_admission_v1.json')
    require(admission.get('root_authorized_once') is True
        and admission['manifest_sha256'] == digest(path), 'Original admission differs')
    manifest = load(path)
    for name, expected in manifest['source_sha256'].items():
        require(digest(ROOT / name) == expected, 'Manifest source differs: ' + name)
    return manifest
