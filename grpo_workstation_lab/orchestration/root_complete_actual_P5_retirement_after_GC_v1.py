"""Finish the interrupted P5 retirement; terminal checks only, no more signals."""
import argparse
import ast
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
import qatservicev90_eval_parent_support_v1 as s
import root_close_actual_PP1_p5_pool_v1 as original

identities = ['FRESHHEADPP1THREEFASTAPI5ITER6', 'RESUMHEADPP1P5A',
    'RESUMHEADPP1P5B', 'RESUMHEADPP1P5C', 'RESUMFROZENP6']
EPOCHS = [(711554, 8530121, '0b598543b3fd4e92b98dc812bcaf85e8'),
    (703498, 8500308, '620a71091d0743639e8ba6c080d1b891'),
    (702975, 8500140, '1600d3c0b4654853b6179d07a758ba40'),
    (702492, 8499965, '8868085936f545319916c95bf103bd37'),
    (701002, 8499639, '318be951924e4ecc8a33452c19a2ec55')]
FAILURE = LAB / 'experiments/FRESHHEADPP1THREEFASTAPI5ITER6/root_original_P5_five_owner_retirement_execution_v1.json'


def prepared():
    assert s.sha(Path(original.__file__)) == '057e29ebd8fcc320b292f960fe027eb7b9ef17ebe9a1d1332a0bae282c827cd6'
    assert s.sha(FAILURE) == 'f4098ee0b80cac546494d59d4dcbce2dfd9bbd0ff079f12eace55bea9d68c3c2'
    failure = json.loads(FAILURE.read_text())
    assert failure['returncode'] == 1 and 'FileNotFoundError' in failure['stderr']
    assert '/grpo-lab-resumfrozenp6.service/cgroup.procs' in failure['stderr']
    tree = ast.parse(original.closure_source())
    start = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == 'selected')
    tail = ast.Module(body=tree.body[start:], type_ignores=[])
    # This exact suffix retains GPU absence, flock, all five lease identities,
    # atomic state replacement and every owned-private-TMP predicate.
    return compile(ast.fix_missing_locations(tail), __file__, 'exec')


def main(execute=False):
    tail = prepared()
    if not execute:
        print(json.dumps({'CPU_dry_only': True, 'runtime_actions': 0,
            'original_final_retirement_suffix_unchanged': True, 'signals': 0})); return
    ops, records = s.Ops(), []
    for identity, epoch in zip(identities, EPOCHS):
        out = LAB / 'experiments' / identity
        owner = json.loads((out / 'parent_owned_v1.json').read_text())
        manifest = json.loads((out / 'manifest.json').read_text())
        assert (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) == epoch
        terminal = s.terminal_owned(ops, owner)
        receipt = out / 'root_actual_terminal_before_final_native_group6_v1.json'
        if identity != 'RESUMFROZENP6':
            proof = json.loads(receipt.read_text())
            assert proof['original_owner'] == owner and proof['terminal'] == terminal
        else:
            assert not receipt.exists()
            s.create(receipt, {'kind': 'root_actual_terminal_before_final_native_group6_v1',
                'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': owner,
                'terminal': terminal, 'action': 'terminal_verified_after_previously_issued_exact_stop_and_GC_race',
                'actual_preterminal_properties': None,
                'preterminal_properties_limitation': 'Original failure occurred after the exact stop; its unsaved local memory observation is unavailable and is not inferred.',
                'preserved_failure': {'path': str(FAILURE), 'sha256': s.sha(FAILURE)},
                'source_sha256': s.sha(Path(__file__))})
        records.append((identity, owner, receipt, manifest))
    exec(tail, {**globals(), 'ops': ops, 'records': records})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    main(parser.parse_args().execute)
