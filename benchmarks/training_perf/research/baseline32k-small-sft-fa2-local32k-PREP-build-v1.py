"""Held bundled FlashAttention diagnostic source pins; no GPU or tensor reads."""
import argparse
import copy
from pathlib import Path
worker = __import__('baseline32k-small-sft-fa2-local32k-worker-v1')
old_build = __import__('baseline32k-small-sft-fa4-local32k-PREP-build-v1')
HERE, ROOT = worker.HERE, worker.ROOT


def build():
    value = copy.deepcopy(worker.read(worker.prior.PREP))
    value.update(schema='current32K_local_FA2_complete_VJP_PREP_v1',
        job_label='baseline32k-small-SFT-FA2-local32K-AD102-v1',
        execution=worker.EXECUTION, timeout_seconds=120,
        cost=worker.operation.LIMITS, policy=worker.operation.POLICY,
        reference='Identical represented BF16 input/incoming, original local512 mask, complete FW/VJP and tiled FP32 reference.',
        decision='Does the installed bundled FlashAttention2 local512 path preserve the same-input complete FW/VJP? No full model, timing or training promotion.',
        actual_compile_or_numerical_qualified=False, compiler_cache_reserve_bytes=0)
    closure = worker.observer.private(old_build.sources, None, [],
        globals_override=dict(worker=worker,
            controller=__import__('baseline32k-small-sft-fa2-local32k-controller-v1'),
            __file__=__file__))()
    value['source_sha256'].update(closure)
    proof = HERE/(worker.PREFIX+'CPUproof-v1.json')
    value['bundled_CPU_proof'] = dict(path=str(proof), sha256=worker.sha(proof))
    value['source_sha256'][str(proof)] = worker.sha(proof)
    inventory = HERE/'baseline32k-fa4-native-dependency-python-inventory-v1.json'
    for row in worker.read(inventory)['source_pins']:
        value['source_sha256'][row['path']] = row['sha256']
    value['source_sha256'][str(inventory)] = worker.sha(inventory)
    receipt = HERE/'baseline32k-torch-bundled-flash-source-review-v1.json'
    source = worker.read(receipt)
    value['bundled_source_review'] = dict(path=str(receipt), sha256=worker.sha(receipt))
    value['source_sha256'][str(receipt)] = worker.sha(receipt)
    for row in source['sources']:
        value['source_sha256'][row['local_path']] = row['sha256']
    for name in ('_flash_attention_forward_ops.h', '_flash_attention_backward_ops.h'):
        header = ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/include/ATen/ops'/name
        value['source_sha256'][str(header)] = worker.sha(header)
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    if parser.parse_args().prepare:
        worker.write(worker.PREP, build())
    else:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_reads":0}')
