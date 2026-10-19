"""Original26-response and cross6 gates before any segmented-attention actor run."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_mtp4_lanes12 as base
from inference_adk_request_screen import sha

CONFIGURE = base.configure
EXTENSION = 'inference_31b_mtp4_attention_worker.AttentionMTP4Witness'


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache)
    normalize = benchmark.normalize
    def configured(config,prepared=None):
        value = normalize(config,prepared)
        args = value['vllm_extra_args']; index = args.index('--worker-extension-cls')+1
        assert args[index] == base.EXTENSION
        args[index] = EXTENSION
        return value
    benchmark.normalize = configured


def screen(selected,config,directory,worker,*,clock,spec):
    def witness(edge):
        reply = base.history.post(config['port'],'collective_rpc',
            dict(method='gemma31b_attention_witness',timeout=30))
        (directory/f'attention_{edge}_witness.json').write_text(json.dumps(reply,indent=2)+'\n')
        assert len(reply['results']) == 6 and all(r['installed'] and r['native_delegate']
            and r['kernel_bodies_unchanged'] for r in reply['results'])
        if edge == 'after': assert all(r['selected_host_launches'] > 0 for r in reply['results'])
    witness('before')
    result = base.SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    reference = Path(spec['cache_pinned_frozen_reference'])
    assert sha(reference) == spec['cache_pinned_frozen_reference_sha256']
    base.history.frozen_match(json.loads(reference.read_text())['responses'],
        json.loads((directory/'natural_pipeline/serial_before.json').read_text())['responses'])
    base.choices(directory,'after_attention_screen')
    witness('after')
    result.update(cache_pinned_cross_configuration_frozen_gate_passed=True,ADK_actor_executed=False,
        scope='Original8public/18frozen serial/concurrent6/serial plus6retained crossconfiguration '
            'token/text/finish/top5/5e-4 comparisons. Operation-screened native16-segment/M16 '
            'q5 singleton32Q4KV/global512 dispatch only; native FP32 scratch and all other '
            'paths preserved. No actors/full quality/600s or default promotion from this screen.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    before = base.configure,base.screen
    base.configure,base.screen = configure,screen
    try: return base.run(args,spec)
    finally: base.configure,base.screen = before


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); args = parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
