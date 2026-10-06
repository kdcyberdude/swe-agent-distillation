"""CPU validation of actual mini-SWE trajectory envelopes; frozen projection unchanged."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import summary_fidelity_API_projection_v1 as previous
ROOT,LAB=previous.ROOT,previous.LAB
need,sha=previous.need,previous.sha
projected_incremental=previous.projected_incremental
RECEIPTS=previous.RECEIPTS


def trajectory_config(raw):
    nested=raw.get('info',{}).get('config')
    direct=raw.get('config')
    need(isinstance(nested,dict) or isinstance(direct,dict),'Actual trajectory model configuration missing')
    if nested is not None and direct is not None:
        need(nested==direct,'Ambiguous trajectory configuration envelopes')
    config=nested if nested is not None else direct
    model=config.get('model',{})
    need(model.get('set_cache_control','unsupported') is None,'Actual neutral API cache configuration required')
    return config,'info.config' if nested is not None else 'config'


def _validate_native(run,raw):
    config,location=trajectory_config(raw)
    # Only the configuration accessor changes. Disk bytes, indexed messages,
    # actual API method identity, receipts and chronological source gates stay frozen.
    value=previous._validate_native(run,{**raw,'config':config})
    value['proof']['actual_trajectory_configuration_location']=location
    value['proof']['actual_trajectory_configuration_sha256']=sha(json.dumps(config,sort_keys=True,ensure_ascii=False).encode())
    value['proof']['configuration_accessor_source_sha256']={
        str(Path(__file__).relative_to(ROOT)):sha(Path(__file__).read_bytes()),
        str(Path(previous.__file__).relative_to(ROOT)):sha(Path(previous.__file__).read_bytes())}
    value['proof']['frozen_runtime_projection_source_unchanged']=True
    return value


def validate_projection_receipts(run_dir,raw_trajectory):
    run=Path(run_dir).resolve();need(run.is_relative_to(LAB/'experiments'),'Only actual lab episode evidence permitted')
    need(json.loads((run/'trajectory.json').read_text())==raw_trajectory,'Actual raw trajectory bytes/value changed')
    trajectory_config(raw_trajectory)
    result=subprocess.run([str(ROOT/'benchmarks/agent-env/bin/python'),str(Path(__file__)),
        '--validate-run',str(run)],check=True,capture_output=True,text=True,timeout=90,
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'2',
            'MKL_NUM_THREADS':'2','LITELLM_LOCAL_MODEL_COST_MAP':'True'})
    value=json.loads(result.stdout);return value['messages'],value['proof']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--validate-run',type=Path);args=parser.parse_args()
    need(args.validate_run is not None,'CPU validation run required')
    run=args.validate_run.resolve();need(run.is_relative_to(LAB/'experiments'),'Only lab evidence permitted')
    print(json.dumps(_validate_native(run,json.loads((run/'trajectory.json').read_text()))))
