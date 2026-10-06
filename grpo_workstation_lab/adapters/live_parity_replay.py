"""Six-rank QAT-effective learner replay of a new live raw-logprob capture."""

import argparse
import json
import math
import os
from pathlib import Path
import sys

from live_parity_capture import KINDS, SOURCE_SHA256
from qat_policy_parity import compare_selected, sha256
from qat_train import BASE, ROOT, init_qat_fsdp2_policy


def validate_capture(path: Path) -> tuple[dict, list[dict]]:
    capture = json.loads(path.read_text())
    identity = capture.get('server_identity') or {}
    if (capture.get('schema_version') != 1 or capture.get('logprobs_mode') != 'raw_logprobs'
            or capture.get('loaded_bytes_verified') is not False
            or identity.get('source_sha256') != SOURCE_SHA256
            or identity.get('policy_version') != 'base'
            or identity.get('vllm_version') != '0.30.0'
            or {c.get('kind') for c in capture.get('cases', [])} != KINDS
            or len(capture['cases']) != 3):
        raise ValueError('Capture identity, mode or case set differs')
    argv = identity.get('server_argv') or []
    if argv.count('--logprobs-mode') != 1 or argv[argv.index('--logprobs-mode') + 1] != 'raw_logprobs':
        raise ValueError('Raw logprobs mode was not explicit at startup')
    if not capture.get('process_tree') or not capture.get('startup_source_hashes'):
        raise ValueError('Missing process or startup source references')
    if sha256(BASE / 'model.safetensors') != SOURCE_SHA256:
        raise ValueError('Learner QAT source bytes changed')
    for name, digest in identity['model_files_sha256'].items():
        if sha256(BASE / name) != digest:
            raise ValueError(f'Learner model source changed: {name}')
    cases = []
    for item in capture['cases']:
        request, selected = item['request'], item['selected']
        prompt, output = selected['prompt_token_ids'], selected['output_token_ids']
        if (request['prompt'] != prompt or not output or len(prompt) > 2048 or len(output) > 32
                or request['model'] != identity['served_alias']
                or any(request.get(k) != v for k, v in {'temperature': 1.0, 'top_p': 1.0,
                                                        'top_k': 0, 'echo': True,
                                                        'add_special_tokens': False,
                                                        'watermarking': False}.items())):
            raise ValueError('Capture request or exact IDs differ')
        old = selected['selected_prompt_logprobs'][1:] + selected['selected_output_logprobs']
        if (len(old) != len(prompt) + len(output) - 1 or
                any(type(x) not in (int, float) or not math.isfinite(x) for x in old)):
            raise ValueError('Selected logprobs incomplete')
        cases.append({'rank': len(cases), 'rollout_id': item['name'],
                      'input_ids': prompt + output, 'positions': list(range(1, len(prompt) + len(output))),
                      'old_logprobs': old, 'kind': item['kind']})
    return capture, cases


def replay(args) -> None:
    if os.environ.get('QAT_LAB_GPU_LEASE') != '1' or os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID' or os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3,4,5':
        raise RuntimeError('Parent six-GPU PCI-ordered lease required')
    import torch
    import torch.distributed as dist
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    import resum_training as resum
    from qat_full_update import verify_rank_device_identity

    rank = int(os.environ['LOCAL_RANK'])
    verify_rank_device_identity(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    try:
        if dist.get_world_size() != 6:
            raise ValueError('Exactly six ranks required')
        bundle = [None]
        if rank == 0:
            try:
                capture, cases = validate_capture(args.capture)
                bundle[0] = {'cases': cases, 'capture_sha256': sha256(args.capture),
                             'server_config_sha256': capture['server_config_sha256']}
            except Exception as exc:
                bundle[0] = {'error': f'{type(exc).__name__}: {exc}'}
        dist.broadcast_object_list(bundle, src=0)
        if 'error' in bundle[0]:
            raise ValueError(bundle[0]['error'])
        policy = resum.make_policy(BASE, rank=32, alpha=64, attention_backend='sdpa')
        if policy.config.final_logit_softcapping != 30:
            raise ValueError('Unexpected final logit softcap')
        policy, _ = init_qat_fsdp2_policy(policy, BASE)
        policy.eval()
        case = bundle[0]['cases'][rank % 3]
        ids = torch.tensor(case['input_ids'], dtype=torch.long, device='cuda')
        positions = torch.tensor(case['positions'], dtype=torch.long, device='cuda')
        with torch.no_grad():
            hidden = policy(ids.unsqueeze(0)).squeeze(0)
            values = resum.selected_logprobs(hidden, policy.lm_head, ids, positions,
                                              chunk_size=64, softcap=30)
        result = compare_selected({**case, 'rank': rank}, values.float().cpu().tolist())
        result['kind'] = case['kind']
        result['peak_cuda_reserved_gib'] = torch.cuda.max_memory_reserved(rank) / 2**30
        gathered = [None] * 6
        dist.all_gather_object(gathered, result)
        if rank == 0:
            report = {'schema_version': 1, 'capture_sha256': bundle[0]['capture_sha256'],
                      'server_config_sha256': bundle[0]['server_config_sha256'],
                      'base_sha256': SOURCE_SHA256, 'policy_version': 'base',
                      'limits_predeclared': {'mean_abs_nats': 0.02, 'max_abs_nats': 0.10},
                      'provisional_screen_pass': all(x['within_provisional_tolerance'] for x in gathered),
                      'loaded_serving_bytes_verified': False, 'qualified_for_optimizer': False,
                      'results': gathered}
            if args.output.exists():
                raise FileExistsError(args.output)
            args.output.write_text(json.dumps(report, indent=2) + '\n')
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    replay(parser.parse_args())


if __name__ == '__main__':
    main()
