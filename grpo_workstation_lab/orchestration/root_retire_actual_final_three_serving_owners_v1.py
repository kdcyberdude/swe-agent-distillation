"""ROOT-only final serving retirement after all eight strict paired outcomes; default dry."""
import argparse
import ast
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

import qatservicev90_eval_parent_support_v1 as s
from qatservicev90_cgroup_retirement_race_ops_v1 import RetirementRaceOps
LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
ORIGINAL = LAB / 'orchestration/root_close_actual_PP1_p1_pool_v1.py'
ORIGINAL_SHA = '40e13a8812d5f15e7885501134a78839ef0ffccdf29c8f7b9c9aa2ab8da5c404'
EPOCHS = {
    'RESUMHEADPP1FINALCURRENT1': (793832, 9321437, 'b013405898c1493fb3237be4804f5114'),
    'RESUMHEADPP1FINALBASE1': (793378, 9321270, '1f4c0337c0bb4577a297c7121cc4843f'),
    'RESUMFROZENFINALPAIR1': (792683, 9321102, '2e7a5ad65e2b4070908971af7c0bf64f')}


def retirement_tail():
    if s.sha(ORIGINAL) != ORIGINAL_SHA:
        raise RuntimeError('Original exact retirement source changed')
    tree = ast.parse(ORIGINAL.read_text())
    start = next(i for i, node in enumerate(tree.body)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'selected')
    tree.body = tree.body[start:]
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == 'state.PP1_p1_pool_close_v1.tmp':
            node.value = 'state.final_three_serving_close_v1.tmp'
        elif isinstance(node, ast.Constant) and node.value == 'exact_owned_PP1_p1_pool_closed':
            node.value = 'exact_final_three_serving_owners_closed'
    return compile(ast.fix_missing_locations(tree), __file__, 'exec')


def execute(terminal_path, terminal_sha):
    tail = retirement_tail()
    if s.sha(terminal_path) != terminal_sha:
        raise RuntimeError('Exact final collector terminal link required')
    proof = json.loads(terminal_path.read_text())
    collector = LAB / 'experiments/PAIRINTERNALFINALBOOT3B'
    owner = json.loads((collector / 'parent_owned_v1.json').read_text())
    report_path = collector / 'result.json'; report = json.loads(report_path.read_text())
    if not (proof['original_owner'] == owner and proof['complete_capture_verified'] is True
        and proof['classification'] == 'complete_capture' and proof['actual_exitcode'] == 0
        and proof['actual_report'] == {'path': str(report_path), 'sha256': s.sha(report_path)}
        and report['status'] == 'complete_capture' and report['planned_attempts'] == report['terminal_attempts'] == 8
        and report['retry_count'] == 0 and len(report['episodes']) == 8
        and all(row['status'] == 'complete' and row['all_calls_strict_current_verified'] is True
            for row in report['episodes'])):
        raise RuntimeError('All eight strict original paired outcomes and actual terminal required')
    ops = RetirementRaceOps()
    s.terminal_owned(ops, owner)
    state = json.loads((LAB / 'orchestration/state.json').read_text())
    if any(row.get('id') == collector.name and row['state_at_launch'] == 'active' for row in state['leases']):
        raise RuntimeError('Final collector exact lease must already be closed')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    if any(line.split(',')[0].strip() == 'GPU-1738707b-dfa6-96df-839a-a291d4272011' for line in apps.splitlines()):
        raise RuntimeError('Independent GPU5 work must first naturally finish and close')
    records = []
    for identity, epoch in EPOCHS.items():
        out = LAB / 'experiments' / identity
        serving = json.loads((out / 'parent_owned_v1.json').read_text())
        manifest = json.loads((out / 'manifest.json').read_text())
        if (serving['main_pid'], serving['main_start_ticks'], serving['invocation_id']) != epoch:
            raise RuntimeError('Exact original serving owner epoch required')
        receipt = out / 'root_actual_terminal_before_stream_cycle_v1.json'
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved['original_owner'] != serving or saved['terminal'] != s.terminal_owned(ops, serving):
                raise RuntimeError('Earlier exact retirement proof changed')
        else:
            properties = ops.run(['systemctl', '--user', 'show', serving['unit'], '-p', 'MemoryPeak',
                '-p', 'MemoryCurrent', '-p', 'MemoryMax', '-p', 'MemorySwapMax'], timeout=8)
            if properties.returncode:
                raise RuntimeError('Original owned memory properties unavailable')
            action = s.stop_owned(ops, serving)
            s.create(receipt, {'kind': 'ROOT_actual_final_serving_terminal_before_stream_cycle_v1',
                'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': serving,
                'terminal': s.terminal_owned(ops, serving), 'action': action,
                'actual_preterminal_properties': dict(line.split('=', 1) for line in properties.stdout.splitlines()),
                'final_collector_terminal': {'path': str(terminal_path), 'sha256': terminal_sha},
                'source_sha256': s.sha(Path(__file__))})
        records.append((identity, serving, receipt, manifest))
    exec(tail, {**globals(), 'ops': ops, 'records': records})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--collector-terminal', type=Path)
    parser.add_argument('--collector-terminal-sha'); args = parser.parse_args()
    if args.execute:
        if args.collector_terminal is None or args.collector_terminal_sha is None:
            parser.error('Exact naturally closed final collector terminal path/SHA required')
        execute(args.collector_terminal.resolve(), args.collector_terminal_sha)
    else:
        retirement_tail()
        print(json.dumps({'CPU_dry_only': True, 'exact_serving_owners': EPOCHS,
            'collector_complete_and_closed_required': True, 'service_actions': 0, 'GPU6_touched': False}))
