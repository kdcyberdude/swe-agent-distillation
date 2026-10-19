"""Freeze the copied Unsloth adaptation against the running native control."""
import argparse
import ast
import json
from pathlib import Path
import shutil
import sys

try:
    from .prepare import ARTIFACTS,HERE,LINK,ROOT,sha,write
except ImportError:
    from prepare import ARTIFACTS,HERE,LINK,ROOT,sha,write


def prepare(label,native_job,pilot_steps=0,compatibility=False):
    sys.path[:0]=[str(HERE.parent),str(HERE.parent/'sft_convergence')]
    import gpu_queue
    import counters
    collector_build=Path('/alex/gemma_swe_artifacts/rl_baselines_20261013/byte_collector_v3')
    counters.BUILD=collector_build;counters.BINARY=collector_build/'collector'
    dependencies=counters.dependencies
    native=Path(native_job).absolute()/'worker'
    rows=[json.loads((native/f'rank{i}.json').read_text()) for i in range(6)]
    runner_plan=ARTIFACTS/'sft-small-optimized-32k-r32-900s-v1/plan.json'
    control=json.loads(runner_plan.read_text())
    directory=ARTIFACTS/label;directory.mkdir(exist_ok=False)
    source=directory/'source';source.mkdir()
    shutil.copy2(HERE/'unsloth_worker.py',source/'worker.py')
    (source/'common.py').write_text('import json\nfrom pathlib import Path\n\n'+
        'def write(path,value):\n    path=Path(path)\n    temporary=path.with_suffix(".tmp")\n'
        '    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+"\\n")\n    temporary.replace(path)\n')
    for name in ('attention.py','large_sft_attention_probe.py','large_sft_attention_numerical_v2.py'):
        original=HERE.parent/('sft_large_comparison/attention.py' if name=='attention.py' else name)
        text=original.read_text()
        if name=='large_sft_attention_probe.py':
            before='ROOT = HERE.parents[1]';after=f'ROOT = Path({str(ROOT)!r})'
            assert text.count(before)==1
            text=text.replace(before,after,1)
            assert text.replace(after,before,1)==original.read_text()
        (source/name).write_text(text)
    tree=ast.parse((ROOT/'benchmarks/resum_training.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='selected_logprobs')
    (source/'head.py').write_text('from typing import Any\n\n'+ast.get_source_segment((ROOT/'benchmarks/resum_training.py').read_text(),node)+'\n')
    # Module order is persisted in the completed rank report; the running source
    # installs q/v in layer order. Tensor metadata supplies the identical order.
    from safetensors import safe_open
    with safe_open(native/'initial-adapter.safetensors',framework='pt') as stream:
        keys=set(stream.keys())
    config=json.loads((ROOT/'models/gemma-4-E2B-it/config.json').read_text())['text_config']
    order=[f'layers.{i}.self_attn.{proj}.lora_{which}' for i in range(config['num_hidden_layers'])
           for proj in ('q_proj','v_proj') for which in ('A','B')
           if f'layers.{i}.self_attn.{proj}.lora_{which}' in keys]
    import hashlib
    from safetensors.torch import load_file
    initial=load_file(native/'initial-adapter.safetensors')
    import torch
    digest=hashlib.sha256()
    for key in order:
        digest.update(initial[key].contiguous().view(torch.uint8).numpy().tobytes())
    plan_path=LINK/label/'plan.json'
    plan=dict(label=label,arm='unsloth',gpu_uuids=gpu_queue.UUIDS,
        native_job=str(Path(native_job).absolute()),
        model_path=str(ROOT/'models/gemma-4-E2B-it'),checkpoint_identity=control['checkpoint_identity'],
        dataset_path=control['dataset_path'],dataset_sha256=sha(control['dataset_path']),
        initial_adapter=str(native/'initial-adapter.safetensors'),initial_adapter_sha256=digest.hexdigest(),
        adapter_order=order,initial_loss_per_rank=[r['rows'][0]['global_loss_contribution'] for r in rows],
        runtime='/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1',
        image='sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c',
        source_dir=str(source),plan_path=str(plan_path),worker_seconds=600 if pilot_steps else 1500,
        pilot_steps=pilot_steps,hardware_counters=not bool(pilot_steps),attention_compatibility=compatibility,
        source_sha256={str(p):sha(p) for p in source.glob('*.py')},
        counter_runtime_sha256={str(p):sha(p) for p in [*dependencies(),collector_build/'collector.cpp',collector_build/'build.json']},
        counter_scope='Retained collector-v3: identical20ms five-byte counters and strict accepted-sample checks; '
        'exclude only discarded guard0 from CPU timestamp requery, since guard0 contributes no timestamp/bytes. '
        'Every accepted sample/image/metric remains bit-exact and finite; no overlap tolerance.',
        protocol='Same BF16 E2B bytes and native initial r32/alpha64 q/v tensors; same six natural32K documents, '
        'one document per DDP worker, global response-token mean CE, identical native chunk128 softcapped head, '
        'BF16 AdamW1e-5/default wd.01/betas.9,.999/clip1 FP64 norm. Full warmup/reset then900 continuous seconds. '
        'Unsloth loader/PEFT/gradient checkpointing remain enabled; library versions and kernels differ. '
        'Stock SDPA first; any compatibility change is separately screened against unchanged FP64 limits.')
    write(directory/'plan.json',plan)
    paths={HERE/'unsloth_controller.py',
        HERE.parent/'sft_convergence/controller.py',HERE.parent/'sft_convergence/protocol.py',
        HERE.parent/'sft_convergence/counters.py',HERE.parent/'telemetry.py',HERE.parent/'gpu_queue.py',
        ROOT/'benchmarks/gpu_setup/run.py',plan_path,
        LINK/'upstream/manifest.json',LINK/'upstream/manifest-v2.json',
        LINK/'upstream/Gemma4_(E2B)-Text.ipynb',LINK/'upstream/LICENSE',
        Path(plan['dataset_path']),ROOT/'models/gemma-4-E2B-it/config.json',
        ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/Path(native_job).name/'worker/initial-adapter.safetensors'}
    paths|={LINK/label/'source'/p.name for p in source.iterdir()}
    paths|={p for p in dependencies() if p.is_relative_to(ROOT)}
    manifest=dict(label=label,kind='performance' if not pilot_steps else 'diagnostic',gpus=list(range(6)),
        cpu_threads=26,worker_threads=4,max_ram_gib=208,timeout_seconds=plan['worker_seconds']+60,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'unsloth_controller.py'),
            '--plan',str(plan_path),'--output','{output}'],source_sha256={str(p):sha(p) for p in paths},
        decision='User-authorized matched small SFT comparison. '+plan['protocol']+
        ' Exclusive GPUs0–5, GPU6 excluded. Bounded read-only Unsloth container26CPU/192GiB. '
        'Two-update full32K stock capacity/loss/gradient screen precedes the900s baseline; retain all failures.')
    gpu_queue.validate(manifest);write(directory/'queue.json',manifest)
    return directory


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('label');p.add_argument('--native-job',type=Path,required=True)
    p.add_argument('--pilot-steps',type=int,default=0);p.add_argument('--compatibility',action='store_true')
    a=p.parse_args();print(prepare(a.label,a.native_job,a.pilot_steps,a.compatibility))
