"""Explicit prospective score protocol using the unchanged frozen quality campaign."""
import argparse
import json
from pathlib import Path
from types import FunctionType

import inference_adk_qat_quality as original
from inference_adk_qat_quality_benchmark_gate import PROTOCOL, assess


def functions():
    summary=FunctionType(original.summary.__code__,dict(original.summary.__globals__,assess=assess))
    campaign=FunctionType(original.campaign.__code__,dict(original.campaign.__globals__,summary=summary))
    return summary,campaign


def campaign(spec,config,directory):
    if spec['quality'].get('protocol')!=PROTOCOL or spec['quality'].get('mode')!='candidate':
        raise ValueError('Require explicit prospective frozen-benchmark candidate protocol')
    return functions()[1](spec,config,directory)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    spec=json.loads(args.spec.read_text())
    if spec['quality'].get('protocol')!=PROTOCOL or spec['quality'].get('mode')!='candidate':
        raise ValueError('Require explicit prospective frozen-benchmark candidate protocol')
    original.inputs(spec['quality'])
    original.run(args,functional_campaign=lambda config,directory:campaign(spec,config,directory))
