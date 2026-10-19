"""ADK campaign with original FP8/MTP bytes and xhigh enforced before serving."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from inference_adk_campaign_10m import run
from inference_qwen import CHAT_TEMPLATE_KWARGS, validate_reasoning
from inference_qwen_prepare import validate_config


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_model(spec):
    qwen = spec['qwen']
    for key in ('prepare_completion','qualification_contract'):
        if digest(Path(qwen[key])) != qwen[key+'_sha256']:
            raise ValueError('Qwen prerequisite changed: ' + key)
    validate_reasoning(qwen)
    prepared = json.loads(Path(qwen['prepare_completion']).read_text())
    model = Path(spec['overrides']['model_dir'])
    if not prepared['verified'] or prepared['revision'] != qwen['revision'] or model.resolve() != Path(prepared['destination']).resolve():
        raise ValueError('Use the verified original Qwen FP8 checkpoint')
    for row in prepared['files']:
        path = model / row['name']
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError('Original checkpoint bytes changed: ' + row['name'])
    validate_config(json.loads((model/'config.json').read_text()))
    flags = spec['overrides']['vllm_extra_args']
    mtp = json.loads(flags[flags.index('--speculative-config')+1])
    template = json.loads(flags[flags.index('--default-chat-template-kwargs')+1])
    if mtp != dict(method='mtp',num_speculative_tokens=4) or template != CHAT_TEMPLATE_KWARGS:
        raise ValueError('Preserve MTPk4 and xhigh thinking template')
    if flags[flags.index('--mamba-ssm-cache-dtype')+1] != 'float32' or flags[flags.index('--kv-cache-dtype')+1] != 'auto':
        raise ValueError('Preserve FP32 recurrent states and BF16 KV')
    return dict(verified=True,repo=prepared['repo'],revision=prepared['revision'],
                files=prepared['files'],thinking=template,mtp=mtp,
                scope='Every original file size and SHA256 checked before model startup/timing; no re-quantization.')


def mtp_audit(path):
    last = None
    for line in path.open():
        row = json.loads(line)
        if 'metrics' in row:
            last = row['metrics']
    if last is None:
        raise ValueError('Missing actual MTP counters')
    def counter(name):
        return sum(value for key,value in last.items() if key.startswith('vllm:'+name+'_total{'))
    drafted,accepted = counter('spec_decode_num_draft_tokens'),counter('spec_decode_num_accepted_tokens')
    positions = {int(re.search(r'position="(\d+)"',key).group(1)) for key in last
                 if key.startswith('vllm:spec_decode_num_accepted_tokens_per_pos_total{')}
    passed = drafted > 0 and 0 <= accepted <= drafted and positions == set(range(4))
    return dict(passed=passed,drafted=drafted,accepted=accepted,
                accepted_fraction=accepted/drafted if drafted else None,positions=sorted(positions))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    preflight = verify_model(spec)
    (args.output.parent/'model-preflight.json').write_text(json.dumps(preflight,indent=2)+'\n')
    run(args,spec)
    location = json.loads((args.output/'campaign_location.json').read_text())
    audit = mtp_audit(Path(location['directory'])/'performance/server_metrics.jsonl')
    (args.output/'mtp_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    if not audit['passed']:
        raise ValueError('MTPk4 must actually draft with all four counter positions')
