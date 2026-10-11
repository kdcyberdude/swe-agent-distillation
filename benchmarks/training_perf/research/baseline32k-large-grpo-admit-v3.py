"""Admit the original-interpreter repair after the retained prelaunch failure."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    assert os.sched_getaffinity(0) == {45} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    spec = importlib.util.spec_from_file_location('root_prior_admission', HERE/'baseline32k-large-grpo-admit-v1.py')
    prior = importlib.util.module_from_spec(spec); spec.loader.exec_module(prior)
    failed = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-grpo-TRAIN8-collection-v1/worker/result.json'
    result = json.loads(failed.read_text())
    assert result['error']['message'] == 'Controller interpreter needs callable pidfd functions'
    assert result['phases'] == [] and result['optimizer_steps'] == result['complete_cycles'] == 0
    actor = HERE/'baseline32k-large-grpo-cycle-task8-epoch0-resume-20261008-admitted-plan-v3.json'
    builder = HERE/'baseline32k-large-grpo-cycle-collection-PREP-build-v3.py'
    subprocess.run([str(ROOT/'benchmarks/.venv/bin/python'),str(builder),
                    '--collector-plan',str(actor)],check=True,timeout=120)
    prep_path = HERE/'baseline32k-large-grpo-cycle-collection-PREP-v3.json'
    prep = json.loads(prep_path.read_text())
    assert prep['command'][0] == '/usr/bin/python3'
    assert prep['gpus'] == list(range(6)) and prep['cpu_threads'] == 26
    assert prep['max_ram_gib'] == 152 and prep['timeout_seconds'] == 3600
    sys.path.insert(0, str(HERE.parent))
    from gpu_queue import LAB, sample
    owners = sample(LAB)
    assert not owners['active_lab_jobs']
    assert all(all(row['type'] == 'G' for row in owners['gpus'][i]['owners']) for i in range(6))
    sources = {**prep['source_sha256'],str(prep_path):prior.sha(prep_path),
               str(failed):prior.sha(failed),str(Path(__file__).resolve()):prior.sha(__file__)}
    reviewed = prior.review(sources,HERE/'baseline32k-large-grpo-exclusive-collection-root-review-v3.json',
        'Original controller interpreter with callable pidfd operations; pinned pure Python '
        'NVML binding only. Failed prelaunch consumed no episode. Preserve original collector '
        'and all-six isolation/counter scope; no learner or complete-cycle qualification.',
        current_owner_snapshot=owners, retained_prelaunch_failure=prior.link(failed))
    admitted = dict(prep,default_off=False,dispatch_allowed=True,root_source_admission=reviewed,
        source_sha256={**sources,reviewed['path']:reviewed['sha256']})
    ap = HERE/'baseline32k-large-grpo-cycle-collection-admitted-v3.json'
    prior.write(ap,admitted)
    fields = ('command','gpus','cpu_threads','worker_threads','max_ram_gib','timeout_seconds',
              'max_gpu_memory_mib','environment','kind','diagnostic_timing',
              'root_authorized_once','dispatch_allowed','decision')
    manifest = {key:admitted[key] for key in fields}
    manifest.update(label='baseline32k-large-grpo-TRAIN8-collection-v3',
        source_sha256={**admitted['source_sha256'],str(ap):prior.sha(ap)})
    print(json.dumps(prior.write(HERE/'baseline32k-large-grpo-collection-manifest-v3.json',manifest)))


if __name__ == '__main__':
    main()
