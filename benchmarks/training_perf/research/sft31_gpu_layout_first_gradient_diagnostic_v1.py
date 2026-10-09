"""CPU-only actual first-update comparisons; no model, GPU or quality replay."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOBS = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs'
HELPER = HERE / 'sft31_gpu_input_layout_sft_pair_readout_v1.py'
HELPER_SHA = '3babd8d5f1012ae99a011afc4f26e6fe69384331c5b8b531238f85619f4ce195'
LABELS = {'CPU_quality': 'sft31_six_varying_quality_cached_v1_r6',
    'GPU_quality': 'sft31_gpu_input_layout_quality_v1_r6',
    'CPU_prefix': 'sft31_gpu_input_layout_sft_control_v1_r1',
    'GPU_prefix': 'sft31_gpu_input_layout_sft_candidate_v1_r1'}


def run():
    require = lambda value, reason: None if value else (_ for _ in ()).throw(ValueError(reason))
    require(hashlib.sha256(HELPER.read_bytes()).hexdigest() == HELPER_SHA, 'Frozen array helper changed')
    spec = importlib.util.spec_from_file_location('_same_initial_gradient_diagnostics', HELPER)
    diag = importlib.util.module_from_spec(spec); spec.loader.exec_module(diag)
    reports = {}
    for name, label in LABELS.items():
        job = JOBS / label
        result, receipt = [diag.read(job / p) for p in ('worker/result.json', 'receipt.json')]
        require(receipt['exit_code'] == 0 and not receipt['timed_out'] and receipt['reason'] == 'completed',
                'Retained job must have a clean lifetime')
        reports[name] = result
    common = reports['CPU_quality']
    for name, result in reports.items():
        require(all(result[k] == common[k] for k in ('inputs_sha256', 'source_sha256', 'model_config_sha256',
            'checkpoint_header_sha256', 'checkpoint_bytes', 'uuids', 'lora_rank', 'lora_alpha', 'softmax',
            'activation_storage', 'checkpoint_cache', 'native_prepared_cache', 'native_host_input_cache')),
                'Common represented checkpoint, initial schedule and arithmetic source')
        for rank, (a, b) in enumerate(zip(common['per_rank'], result['per_rank'])):
            require(a['initial_adapter_sha256'] == b['initial_adapter_sha256']
                and a['parameter_names'] == b['parameter_names']
                and all(a['rows'][1][k] == b['rows'][1][k] for k in ('batch_index', 'batch_sha256',
                    'input_tokens', 'target_tokens', 'global_input_tokens', 'global_target_tokens', 'optimizer_step')),
                    'Common update1 initial state and batch/mask')
    import numpy as np
    comparisons = []
    pairs = [('CPU_prefix', 'CPU_quality'), ('GPU_prefix', 'GPU_quality'), ('CPU_quality', 'GPU_quality')]
    for left, right in pairs:
        ranks, named = [], []
        for rank, (a, b) in enumerate(zip(reports[left]['per_rank'], reports[right]['per_rank'])):
            names = {f'parameter_{i}': name for i, name in enumerate(a['parameter_names'])}
            x = JOBS / LABELS[left] / f'worker/rank{rank}.gradients.safetensors'
            y = JOBS / LABELS[right] / f'worker/rank{rank}.gradients.safetensors'
            actual = diag.arrays(x, y, names, np, gradient=True)
            require(actual['raw_ordered_tensor_sha256'] == [r['rows'][1]['gradient_sha256'] for r in (a, b)],
                    'Retained raw preclip arrays are actual update1, not finalupdate6')
            named.extend(dict(t, physical_gpu=rank) for t in actual['named_tensors'])
            ranks.append({'physical_gpu': rank, 'input_tokens': a['rows'][1]['input_tokens'],
                'input_1024_chunks': math.ceil(a['rows'][1]['input_tokens'] / 1024),
                'combined_relative_l2': actual['combined_relative_l2'],
                'all_byte_exact': actual['all_byte_exact'], 'raw_ordered_tensor_sha256': actual['raw_ordered_tensor_sha256'],
                'global_loss_contribution': [r['rows'][1]['global_loss_contribution'] for r in (a, b)],
                'observed_global_adapter_grad_norm': [r['rows'][1]['adapter_grad_norm'] for r in (a, b)]})
        comparisons.append({'reference': left, 'candidate': right, 'per_GPU': ranks,
            'all_LoRA_A_gradients_zero_exact': all(t['byte_exact'] and t['nonzero_elements'] == [0,0]
                for t in named if '.lora_A.' in t['name']),
            'largest_named_relative_l2': sorted(named, key=lambda t:
                t['relative_l2'] if t['relative_l2'] is not None else math.inf, reverse=True)[:20]})
    evidence = [Path(__file__), HELPER, HERE / 'sft31-gpu-input-layout-quality-v1-independent-readout.json']
    for label in LABELS.values():
        job = JOBS / label
        evidence += [job / name for name in ('job.json','receipt.json','launch.json','worker/result.json')]
        evidence += list((job / 'worker').glob('rank*.gradients.safetensors'))
    return {'schema':'sft31_gpu_layout_first_gradient_diagnostic_v1', 'status':'actual_common_initial_gradient_comparisons',
        'jobs':{name:str(JOBS/label) for name,label in LABELS.items()}, 'comparisons':comparisons,
        'scope':'Retained update1 preclip local BF16 gradients. Both quality arms have initial no-grad heldout evaluation; prefix arms do not. Common math/source/input/init is verified, but differing allocation/evaluation history prevents calling these identical-recipe repeatability tests.',
        'preserved_quality_failure':{'candidate_minus_cached_reference_NLL':.0368203299024894,'margin':.01,
            'status':'PILOT_NLL_POINT_ESTIMATE_EXCEEDS_MARGIN'},
        'first_intermediate_operator_observed':None,
        'causal_limit':'These final local adapter gradients do not localize an earlier attention/native/collective operation. No amount of same-arm gradient variance alone proves harmless numerical error or quality equivalence.',
        'evidence_sha256':{str(p):diag.sha(p) for p in evidence}}


if __name__ == '__main__':
    os.sched_setaffinity(0,{32,33})
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[key]='2'
    began, stop = time.monotonic(), threading.Event()
    def guard():
        while not stop.wait(.05):
            if time.monotonic()-began>110 or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024>2*1024**3:
                os._exit(86)
    watcher=threading.Thread(target=guard,daemon=True);watcher.start()
    report=run();stop.set();watcher.join(timeout=1)
    report['CPU_resources']={'affinity':sorted(os.sched_getaffinity(0)),'elapsed_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'RSS_cap_bytes':2*1024**3,
        'Torch_imports':int('torch' in sys.modules),'GPU_contexts':0}
    path=HERE/'sft31-gpu-layout-first-gradient-diagnostic-v1.json'
    with path.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'path':str(path),'comparison_rL2':[[r['combined_relative_l2'] for r in c['per_GPU']]
        for c in report['comparisons']],'CPU_resources':report['CPU_resources']}))
