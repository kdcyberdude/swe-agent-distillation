"""Pin an Unsloth packed-QAT SFT pilot or 900-second measurement."""
import argparse
import json
from pathlib import Path
import shutil
import sys

try:
    from .common import sha, write
except ImportError:
    from common import sha, write

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARTIFACTS = Path('/alex/gemma_swe_artifacts/sft_large_comparison_20261015')
LINK = ROOT/'benchmarks/results/training_perf/sft_large_comparison_20261015'


def device_placement():
    mapping = {'model.language_model.embed_tokens':0, 'model.language_model.rotary_emb':0,
        'model.language_model.norm':5, 'model.vision_tower':0, 'model.embed_vision':0, 'lm_head':0}
    mapping.update({f'model.language_model.layers.{i}':i//10 for i in range(60)})
    return mapping


def prepare(label, native_plan, pilot_steps=0):
    sys.path.insert(0, str(HERE.parent))
    import gpu_queue
    sys.path.insert(0, str(HERE.parent/'sft_convergence'))
    from counters import dependencies
    native = json.loads(Path(native_plan).read_text())
    control=Path(native['artifact_directory'])
    initial_loss=sum(json.loads((control/f'rank{i}.json').read_text())['rows'][0]['global_loss_contribution'] for i in range(6))
    directory = ARTIFACTS/label; directory.mkdir(exist_ok=False)
    source = directory/'source'; source.mkdir()
    files = {'worker.py':HERE/'unsloth_worker.py', 'common.py':HERE/'common.py',
             'attention.py':HERE/'attention.py',
             'large_sft_attention_probe.py':HERE.parent/'large_sft_attention_probe.py',
             'large_sft_attention_numerical_v2.py':HERE.parent/'large_sft_attention_numerical_v2.py'}
    for name, path in files.items():
        shutil.copy2(path, source/name)
        if name=='large_sft_attention_probe.py':
            text=path.read_text()
            before='ROOT = HERE.parents[1]'
            after=f'ROOT = Path({str(ROOT)!r})'
            assert text.count(before)==1
            rendered=text.replace(before,after,1)
            assert rendered.replace(after,before,1)==text
            (source/name).write_text(rendered)
    model = Path(native['checkpoint_identity']['path']).parent
    data = Path(native['inputs'])
    plan_path = LINK/label/'plan.json'
    device_map = device_placement()
    # Every text rank participates; the unused multimodal branch is explicitly
    # placed, rather than allowing the planner to reserve whole cards for it.
    plan = dict(label=label, arm='unsloth', gpu_uuids=gpu_queue.UUIDS,
        model_path=str(model), checkpoint_identity=native['checkpoint_identity'],
        dataset_path=str(data), dataset_sha256=sha(data), device_map=device_map,
        runtime='/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1',
        image='sha256:e28aab52093414d43498c6b86d0d327752447b431e78ac9b53acba2f7712661c',
        source_dir=str(source), plan_path=str(plan_path), worker_seconds=3600,
        pilot_steps=pilot_steps, hardware_counters=not bool(pilot_steps),
        initial_loss_reference=initial_loss,initial_loss_absolute_tolerance=.02,
        input_sha256={str(data):sha(data),str(model/'config.json'):sha(model/'config.json')},
        source_sha256={str(p):sha(p) for p in source.glob('*.py')},
        counter_runtime_sha256={str(p):sha(p) for p in dependencies()},
        protocol='Same packed QAT bytes, original initialized BF16 r32/alpha64 q/v LoRA, '
                 'six ordered natural32K SFT documents, response-only token-mean CE/global batch6, '
                 'AdamW1e-5/default weight decay .01/betas .9,.999/clip1, reset warmup then900s. '
                 'Unsloth decoder uses equal ten-layer-per-card model sharding; '
                 'optimized decoder uses its original six-rank FSDP/grouped implementation.')
    write(directory/'plan.json', plan)
    pins = [HERE/'unsloth_controller.py', HERE.parent/'sft_convergence/controller.py',
        HERE.parent/'sft_convergence/protocol.py', HERE.parent/'sft_convergence/counters.py',
        HERE.parent/'telemetry.py', HERE.parent/'gpu_queue.py', HERE.parent/'references.json',
        ROOT/'benchmarks/gpu_setup/run.py', plan_path,
        *[LINK/label/'source'/p.name for p in source.iterdir()],
        LINK/'upstream/manifest.json', LINK/'upstream/Gemma4_(31B)-Text.ipynb',
        LINK/'upstream/LICENSE', data, model/'config.json']
    # Counter/library pins outside the repo remain validated by the controller;
    # preserve their digests in the archived plan.
    pins.extend(p for p in dependencies() if p.is_relative_to(ROOT))
    manifest = dict(label=label, kind='performance', gpus=list(range(6)), cpu_threads=26,
        worker_threads=4, max_ram_gib=208, timeout_seconds=3660,
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/'unsloth_controller.py'),
                 '--plan',str(plan_path),'--output','{output}'],
        source_sha256={str(p):sha(p) for p in pins},
        decision='User requests matched large Unsloth/optimized SFT curves. This adapts the copied pinned '
                 'notebook to the same existing QAT checkpoint, real32K documents, r32 q/v topology, '
                 'masked global token-mean objective and native AdamW. All six GPUs exclusively; GPU6 '
                 'excluded. Read-only isolated Unsloth runtime/container,26 CPU and192GiB hard container RAM. '
                 'First real full-length supervised update screens the packed loader/memory before the '
                 '900s baseline; no truncation, synthetic padding, NF4 conversion or quality-equivalence claim.')
    gpu_queue.validate(manifest)
    write(directory/'queue.json', manifest)
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--native-plan', type=Path, required=True)
    parser.add_argument('--pilot-steps', type=int, default=0)
    args = parser.parse_args()
    print(prepare(args.label, args.native_plan, args.pilot_steps))
