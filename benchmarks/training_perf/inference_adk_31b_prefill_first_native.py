"""Original quality/installation gates, then bounded native agents with prefill priority."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_value_columns_native as parent

CONFIGURE=parent.configure
SCHEDULER='inference_31b_prefill_first_pairs.PrefillFirstDecodePairsScheduler'


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache);normalize=benchmark.normalize
    def configured(config,prepared=None):
        value=normalize(config,prepared);args=value['vllm_extra_args'];i=args.index('--scheduler-cls')+1
        assert args[i]==parent.parent.pairs.SCHEDULER;args[i]=SCHEDULER
        return value
    benchmark.normalize=configured


def run(args,spec):
    original=parent.configure;parent.configure=configure
    try:return parent.run(args,spec)
    finally:parent.configure=original


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
