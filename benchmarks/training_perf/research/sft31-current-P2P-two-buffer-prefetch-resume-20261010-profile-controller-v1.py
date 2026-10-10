"""Held original P2P Adam1 controller, rank2 passive complete-update profile."""
import argparse
import importlib.util
from pathlib import Path
import signal
from types import FunctionType

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-two-buffer-prefetch-resume-20261010-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


worker = load(HERE / (PREFIX + 'profile-worker-v1.py'), 'held_P2P_profile_worker')
ancestor = load(HERE / (PREFIX + 'controller-v1.py'), 'frozen_P2P_Adam1_controller')
prior = ancestor.prior
ROOT, PREP, AP, require = worker.ROOT, worker.PREP, worker.AP, worker.require
verify_prefetch = ancestor.verify_prefetch
SEAMS = ((PREFIX + 'worker-v1.py', PREFIX + 'profile-worker-v1.py'),
         ('FORWARD_P2P_PREFETCH_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD', 'FORWARD_P2P_PREFETCH_ADAM1_PROFILE_RANK2_COMPLETED_ALL_QUALIFICATION_HELD'),
         ("'forward_P2P_prefetch':True", "'forward_P2P_prefetch':True,'rank2_complete_update_profile':True"),
         ("<=1*2**30,'Bounded1GiB retained update1 artifacts'", "<=2*2**30,'Bounded2GiB retained P2P profile artifacts'"),
         ("<=1*2**30,'Bounded1GiB final update1 artifacts'", "<=2*2**30,'Bounded2GiB final P2P profile artifacts'"))


def controller_source():
    source = ancestor.controller_source()
    rendered = worker.current.routed(source, SEAMS)
    inverse = rendered
    for before, after in reversed(SEAMS):
        require(inverse.count(after) == 1, 'Unique controller source inverse')
        inverse = inverse.replace(after, before, 1)
    require(inverse == source, 'Complete original Adam1 controller inverse')
    return rendered


_namespace = {**ancestor.run.__globals__, **globals()}
run = FunctionType(ancestor.run.__code__, _namespace, 'run')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(args.plan == AP and args.output, 'Exact held P2P profile controller')
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Whole285s P2P profile controller')))
    signal.alarm(285)
    try: run(args.output)
    finally: signal.alarm(0)


if __name__ == '__main__': main()
