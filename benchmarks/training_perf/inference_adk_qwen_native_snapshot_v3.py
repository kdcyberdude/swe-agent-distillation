"""Corrected all-call native probe with independently copied compiler caches."""
import argparse
import json
from pathlib import Path
import shutil

import inference_adk_qwen_native_snapshot_v2 as probe
from inference_adk_request_screen import sha

native=probe.native


def seed_cache(seed,directory):
    shutil.copytree(seed/'cache',directory/'cache',dirs_exist_ok=True)


def run(args,spec):
    seed=Path(spec['cache_seed']);manifest=seed/'manifest.json'
    if sha(manifest)!=spec['cache_manifest_sha256']:raise ValueError('Compiler cache manifest changed')
    data=json.loads(manifest.read_text())
    if data['image_id']!=spec['image_id']:raise ValueError('Compiler cache image differs')
    for row in data['files']:
        path=seed/'cache'/row['relative']
        if path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:raise ValueError('Compiler cache bytes changed')
    original_run=native.run
    def cached_run(args,settings,configure):
        def setup(benchmark):
            configure(benchmark);original=benchmark.docker_command
            def docker(config,prepared,directory,name):
                seed_cache(seed,directory);return original(config,prepared,directory,name)
            benchmark.docker_command=docker
        return original_run(args,settings,configure=setup)
    native.run=cached_run
    try:return probe.run(args,spec)
    finally:native.run=original_run


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
