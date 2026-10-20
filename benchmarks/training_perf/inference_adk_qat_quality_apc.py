"""Run the frozen native A/A or MTP2 quality campaign with actual all-six APC readback."""
import argparse
import json
from pathlib import Path
import shutil
import time

import inference_adk_qat_quality as original
import inference_adk_qat_quality_v2 as prospective
from inference_adk_qat_mtp2_quality_v2 import validate as validate_mtp2
from inference_adk_metrics_10m import ServerSamples
from inference_adk_prefix_cache_readout import summarize


def cache_readout(path):
    rows=[json.loads(line) for line in path.read_text().split('\n')[:-1]]
    if len(rows)<2:raise ValueError('Require two actual all-six cache snapshots')
    return summarize(rows,rows[0]['before']['monotonic_ns']/1e9-1e-6,
                     rows[-1]['after']['monotonic_ns']/1e9+1e-6)


def observe(spec,config,directory):
    mode=spec['quality']['mode']
    if mode not in ('reference','candidate'):raise ValueError('Unknown frozen quality mode')
    metrics=directory/'performance';metrics.mkdir(exist_ok=True)
    path=metrics/'quality_prefix_cache.jsonl';assert not path.exists()
    sampler=ServerSamples(path,config['port'])
    try:
        expires=time.monotonic()+15
        while True:
            try:before=cache_readout(path);break
            except (OSError,ValueError):
                if time.monotonic()>=expires:raise
                time.sleep(.05)
        assert before['APC_enabled_all_six']
        result=(original.campaign if mode=='reference' else prospective.campaign)(spec,config,directory)
    finally:sampler.close()
    report=cache_readout(path);assert report['APC_enabled_all_six']
    with (metrics/'quality_prefix_cache_readout.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();spec=json.loads(args.spec.read_text())
    assert shutil.disk_usage('/alex/gemma_swe_artifacts').free>=24*2**30
    if spec['quality']['mode']=='candidate':validate_mtp2(spec)
    elif spec['quality']['mode']=='reference':
        assert spec['prospective_quality_diagnostic_reference']['replace_reference'] is False
        original.inputs(spec['quality'])
    else:raise ValueError('Unknown frozen quality mode')
    original.run(args,functional_campaign=lambda config,directory:observe(spec,config,directory))
