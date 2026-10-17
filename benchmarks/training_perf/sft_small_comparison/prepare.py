"""Prepare the user-authorized matched E2B natural32K comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ARTIFACTS=Path('/alex/gemma_swe_artifacts/sft_small_comparison_20261015')
LINK=ROOT/'benchmarks/results/training_perf/sft_small_comparison_20261015'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def prepare(label):
    sys.path[:0]=[str(HERE.parent),str(HERE.parent/'sft_convergence')]
    import gpu_queue
    from counters import dependencies
    if not LINK.exists():
        LINK.symlink_to(ARTIFACTS,target_is_directory=True)
    if LINK.resolve()!=ARTIFACTS:
        raise ValueError('Artifact link belongs to another study')
    upstream=ARTIFACTS/'upstream'
    if not (upstream/'manifest.json').exists():
        write(upstream/'manifest.json',dict(copied_before_adaptation=True,
            original='/alex/gemma_swe_artifacts/small_sft_convergence_20261014/upstream',
            source_repository='https://github.com/unslothai/notebooks',
            sha256={p.name:sha(p) for p in upstream.iterdir() if p.is_file()}))
    directory=ARTIFACTS/label;directory.mkdir(exist_ok=False)
    old=ARTIFACTS.parent/'small_sft30_20261013/small-sft30-BMM-sustained600-20261013-v1.json'
    old_manifest=json.loads(old.read_text())
    paths={Path(n) for n in old_manifest['source_sha256'] if Path(n).is_file()}
    paths|=set(HERE.glob('*.py'))
    paths|={HERE.parent/n for n in ('small_sft_bmm_attention.py','small_sft_flash_attention.py',
       'small_sft_attention_cache23.py','small_sft_rmsnorm.py','telemetry.py')}
    paths|={HERE.parent/'sft_convergence'/n for n in ('counters.py','protocol.py')}
    paths|={p for p in dependencies() if p.is_relative_to(ROOT)}
    paths|={LINK/'upstream'/p.name for p in upstream.iterdir() if p.is_file()}
    model=ROOT/'models/gemma-4-E2B-it'
    identity={p.name:sha(p) for p in model.glob('*.safetensors')}
    write(ARTIFACTS/'model-sha256.json',identity)
    source={str(p):sha(p) for p in paths}
    plan=dict(label=label,arm='optimized',source_sha256=source,
        checkpoint_identity=dict(model=str(model),sha256=identity),
        context_cap=32768,lora_rank=32,measurement_seconds=900,
        dataset_path=str(HERE.parent/'research/e2b-sft-32k-context-resume-20261011-long-e2b-v1.json'),
        decision='User requests two900s E2B SFT baselines, same BF16 checkpoint, admitted six natural32K '
        'Open-SWE documents, r32 alpha64 q/v adapters, seed7, global token mean, AdamW1e-5/default wd.01/clip1. '
        'Reuse numerically and held-out-screened maintained BMM/cache7/fused local/RMSNorm recipe unchanged. '
        'Private seams change only timing, bounded repetitions, initial adapter export and counter rendezvous. '
        'All0–5 exclusive, GPU6 excluded. Whole-job bound1440s/26CPU/128GiB; postwarm900s includes all waits.')
    plan_path=LINK/label/'plan.json';write(plan_path,plan)
    manifest=dict(label=label,kind='performance',gpus=list(range(6)),cpu_threads=26,worker_threads=4,
        max_ram_gib=128,timeout_seconds=1440,environment={'PYTORCH_ALLOC_CONF':'expandable_segments:True'},
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'controller.py'),'--plan',str(plan_path),'--output','{output}'],
        source_sha256={**source,str(plan_path):sha(plan_path)},decision=plan['decision'])
    gpu_queue.validate(manifest);write(directory/'queue.json',manifest)
    return directory


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('label');a=p.parse_args();print(prepare(a.label))
