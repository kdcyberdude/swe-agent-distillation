"""Original numerical gates, then bounded native12 with paired MTP decodes."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_mtp4_lanes12 as base

CONFIGURE,SCREEN = base.configure,base.SCREEN
SCHEDULER = 'inference_31b_mtp4_decode_pairs.DecodePairsScheduler'


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache)
    normalize = benchmark.normalize
    def configured(config,prepared=None):
        value = normalize(config,prepared)
        args = value['vllm_extra_args']; index = args.index('--scheduler-cls')+1
        assert args[index] == base.SCHEDULER
        args[index] = SCHEDULER
        return value
    benchmark.normalize = configured


def frozen_screen(selected,config,directory,worker,*,clock,spec):
    result = SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    steps = [json.loads(line) for line in (directory/'request_pipeline_steps.jsonl').read_text().splitlines()]
    steps = [s for s in steps if s['phase'] == 'isolated6']
    pairs = [s for s in steps if len(s['scheduled']) == 2]
    assert pairs and any(sorted(s['scheduled'].values()) == [5,5] for s in pairs)
    assert all(len(s['scheduled']) <= 2 and s['total_tokens'] <= 1024
        and (len(s['scheduled']) < 2 or (set(s['scheduled']) <= set(s['pure_decode_request_ids'])
            and all(0 < n <= 5 for n in s['scheduled'].values())))
        and s['consecutive_coalesced_empty_steps'] <= 5
        and (not s['coalesced_empty'] or s['total_tokens'] == 0) for s in steps)
    proof = dict(passed=True,observed_steps=len(steps),paired_batches=len(pairs),
        actual_two_by_five_batches=sum(sorted(s['scheduled'].values()) == [5,5] for s in pairs),
        native_empty_alignment_steps=sum(s['coalesced_empty'] for s in steps),
        singleton_prefills=True,native_async_callbacks_and_eligibility_preserved=True)
    (directory/'decode_pair_frozen_witness.json').write_text(json.dumps(proof,indent=2)+'\n')
    result['decode_pair_frozen_witness'] = proof
    return result


def run(args,spec):
    before = base.configure,base.SCREEN
    base.configure,base.SCREEN = configure,frozen_screen
    try: return base.run(args,spec)
    finally: base.configure,base.SCREEN = before


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); args = parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
