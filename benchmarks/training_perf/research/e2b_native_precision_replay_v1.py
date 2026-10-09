"""Bounded first-case repeatability and precision-control diagnostic, no training."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    old = module(HERE / 'e2b_actor_density_v1.py', '_precision_leases')
    for path, digest in plan['source_sha256'].items():
        old.require(old.sha(path) == digest, 'Precision replay input changed: ' + path)
    old.packet_gate(json.loads(Path(plan['original_packet']).read_text()))
    old.inherited_leases((2,))
    old.require(os.environ.get('CUDA_VISIBLE_DEVICES') == old.UUIDS[2]
                and len(os.sched_getaffinity(0)) == 4, 'Require GPU2 and four leased cores')
    import torch
    from safetensors.torch import load_file, save_file
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    started = time.monotonic()
    matmul = torch.backends.cuda.matmul
    controls = [(matmul, 'allow_tf32'), (torch.backends.cudnn, 'allow_tf32'),
                (matmul, 'allow_fp16_reduced_precision_reduction'),
                (matmul, 'allow_bf16_reduced_precision_reduction')]
    defaults = [getattr(owner, name) for owner, name in controls]
    native = module(HERE / 'e2b_grpo_native_v2.py', '_precision_native_factory')
    policy = native.make_policy(device='cuda:0').eval()
    row = json.loads(Path(plan['continuation']).read_text())['rows'][0]
    ids = torch.tensor(row['input_ids'], device='cuda', dtype=torch.long)
    positions = torch.tensor(row['positions'], device='cuda', dtype=torch.long)
    original = torch.tensor(row['actor_generated_vs_native']['native_teacher_forced_logprobs'])
    retained = load_file(plan['head_proof'])['represented_hidden']
    proof, runs, traces = {}, [], {}
    try:
        for label, settings in [('default', defaults), ('strict', [False] * 4), ('default_repeat', defaults)]:
            old.require(time.monotonic() - started < 80, 'Precision replay exceeded 80 seconds')
            for (owner, name), enabled in zip(controls, settings):
                setattr(owner, name, enabled)
            trace, handles = {}, []
            for index, layer in enumerate(policy.text_model.layers):
                def capture(_, __, output, index=index):
                    trace[index] = (output[0] if isinstance(output, tuple) else output).detach().cpu()
                handles.append(layer.register_forward_hook(capture))
            try:
                with torch.no_grad():
                    hidden = policy(ids.unsqueeze(0)).squeeze(0)
                    scores = native.scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
                        chunk_size=128, softcap=policy.config.final_logit_softcapping).cpu()
                    selected = hidden.index_select(0, positions - 1).cpu()
            finally:
                for handle in handles:
                    handle.remove()
            old.require(torch.isfinite(scores).all() and torch.isfinite(selected).all(), 'Nonfinite replay')
            proof[label + '_hidden'], proof[label + '_scores'] = selected, scores
            traces[label] = trace
            runs.append({'mode': label, 'controls': dict(zip(('matmul_TF32', 'cudnn_TF32',
                'FP16_reduced_precision_reduction', 'BF16_reduced_precision_reduction'), settings)),
                'original_scores_exact': torch.equal(scores, original),
                'original_scores_max_abs_error': (scores - original).abs().max().item(),
                'retained_strict_hidden_exact': torch.equal(selected, retained), 'outlier_logprob': scores[31].item()})
        comparisons = []
        for label in ('strict', 'default_repeat'):
            layers = []
            for index in traces['default']:
                a, b = traces[label][index], traces['default'][index]
                layers.append({'layer': index, 'exact': torch.equal(a, b),
                    'relative_L2': (a.float() - b.float()).norm().item() / b.float().norm().item()})
            comparisons.append({'mode': label, 'layers': layers,
                'first_changed_layer': next((r['layer'] for r in layers if not r['exact']), None)})
        args.output.mkdir(exist_ok=True)
        save_file(proof, str(args.output / 'precision-proof.safetensors'))
        old.write(args.output / 'precision-replay.json', {'status': 'diagnostic_complete', 'runs': runs,
            'comparisons': comparisons, 'physical_gpu': 2, 'GPU6_excluded': True,
            'worker_seconds': time.monotonic() - started, 'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'source_sha256': plan['source_sha256'], 'proof_sha256': old.sha(args.output / 'precision-proof.safetensors'),
            'scope': 'One retained base case; repeatability and precision-control effect only; no accuracy or training promotion'})
    finally:
        for (owner, name), enabled in zip(controls, defaults):
            setattr(owner, name, enabled)


if __name__ == '__main__':
    main()
