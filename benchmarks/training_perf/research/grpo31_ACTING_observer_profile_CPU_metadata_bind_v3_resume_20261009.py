"""Frozen C0 metadata binder with only its held MF filename routed to v2."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

import grpo31_ACTING_observer_profile_CPU_prepare_v2_resume_20261009 as prior


def bind(mode):
    old=prior.old
    namespace=dict(old.__dict__,reader=SimpleNamespace(**prior.reader.prepared()),prospective=prior.prospective)
    function=old.bind_metadata;constants=function.__code__.co_consts
    if constants.count('-ready-manifest-v1.json')!=1:raise ValueError('One original MF route required')
    code=function.__code__.replace(co_consts=tuple('-ready-manifest-v2.json' if x=='-ready-manifest-v1.json' else x for x in constants))
    if code.replace(co_consts=constants)!=function.__code__:raise ValueError('C0 metadata body inverse failed')
    FunctionType(code,namespace,function.__name__,function.__defaults__,function.__closure__)(mode)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind-metadata',choices=prior.reader.prior.MODES)
    parser.add_argument('--finish-control-manifest',action='store_true');args=parser.parse_args()
    if os.sched_getaffinity(0)!={45}:raise ValueError('Bounded CPU45 metadata only')
    if args.finish_control_manifest:
        ready=prior.reader.route('original_control')[0];plan=json.loads(ready.read_text())
        output=prior.HERE/(prior.PREFIX+'CPU-original_control-ready-manifest-v2.json')
        prior.old.write(output,prior.old.cpu_manifest(plan,ready))
        print(json.dumps(dict(ready_preparation_path=str(ready),ready_preparation_sha256=prior.sha(ready),
            ready_manifest_path=str(output),ready_manifest_sha256=prior.sha(output))))
    elif args.bind_metadata:bind(args.bind_metadata)
    else:print('DEFAULT_OFF')


if __name__=='__main__':main()
