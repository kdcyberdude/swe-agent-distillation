"""Freeze a four-call native witness; enqueue separately after CPU verification."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parent
PREP = BASE / 'spec_positions_witness_v110'
ARTIFACT = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/prepared_spec_positions_witness_v110')
SOURCE = ROOT / 'benchmarks/training_perf'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def prepare():
    PREP.mkdir(exist_ok=False)
    ARTIFACT.mkdir(exist_ok=False)
    names = ['inference_adk_flops.py', 'inference_adk_qat_spec_compatibility.py',
             'inference_adk_qat_spec_scheduler.py', 'inference_adk_qat_spec_witness.py']
    packaged = {name: (SOURCE / name).read_text() for name in names}
    bundle = ('import os,runpy,sys\nfrom pathlib import Path\n'
              'root=Path("/work/code");root.mkdir(exist_ok=False)\n'
              f'packaged={packaged!r}\n'
              'for name,source in packaged.items():(root/name).write_text(source)\n'
              'sys.path.insert(0,str(root))\n'
              'os.environ["PYTHONPATH"]=str(root)+os.pathsep+os.environ.get("PYTHONPATH","")\n'
              'runpy.run_path(str(root/"inference_adk_qat_spec_witness.py"),run_name="__main__")\n')
    for directory in (PREP, ARTIFACT):
        (directory / 'capture.py').write_text(bundle)
    (PREP / 'prompt.json').write_bytes((BASE / 'GPU_ngram_compatibility_v86/prompt.json').read_bytes())
    contract = dict(reason='V86 proves native compatibility but raw acceptance precedes stop trimming. '
        'V96 failed only the client/internal ID audit; the pinned native input processor adds an8-hex suffix. Eleven updated reconciliation CPU checks pass and the22 scheduler fixtures are unchanged. A real scheduler witness is necessary before speculative '
        'MFU can be credited, and is cheaper than a full six-GPU ADK run.',
        cost='One exclusive physicalGPU0;4CPU/24GiB container/26GiB queue;380s internal plus cleanup, '
        '420s outer. Four original-prompt greedy/eager calls, caps128/1/2/17; no network, weights/input '
        'read-only, caches/output onAlex. Existing queue owners retain priority; GPU6 excluded.',
        checks=['Native source hashes and original QAT config/checkpoint',
                'Actual prefix cache hits versus independently returned native cache counts',
                'Post-stop emitted IDs versus per-request and step useful target query/head FLOPs',
                'Pinned native client/internal ID mapping; reject duplicate or unexpected IDs; retain responses before audit',
                'Retain invalid outputs/failures; no quality, throughput or MFU promotion'])
    write(PREP / 'prospective_contract.json', contract)
    inputs = [SOURCE / name for name in names] + [Path(__file__), SOURCE / 'inference_adk_qat_capture_run.py',
        SOURCE / 'test_inference_adk_qat_spec_scheduler.py', SOURCE / 'test_inference_adk_qat_spec_witness.py',
        SOURCE / 'gpu_queue.py', ROOT / 'benchmarks/gpu_setup/run.py',
        SOURCE / 'test_inference_adk_qat_capture_run.py',
        BASE / 'native_speculative_position_accounting_v88.txt',
        BASE / 'spec_ledger_v96_CPU.txt', BASE / 'spec_witness_v110_CPU.txt', PREP / 'capture.py', ARTIFACT / 'capture.py',
        PREP / 'prompt.json', PREP / 'prospective_contract.json']
    spec = dict(model='/alex/gemma_swe_artifacts/models/gemma-4-e2b-it-qat-w4a16-ct',
        requests=str(PREP / 'prompt.json'), requests_sha256=sha(PREP / 'prompt.json'),
        capture_source=str(ARTIFACT / 'capture.py'), work=str(ARTIFACT / 'work'),
        container='gemma-qat-spec-positions-v110', source_sha256={str(p): sha(p) for p in inputs})
    write(PREP / 'spec.json', spec)
    job = dict(label='adk-e2b-qat-spec-committed-positions-gpu0-20261018-v110', kind='diagnostic', gpus=[0],
        cpu_threads=4, worker_threads=4, max_ram_gib=26, timeout_seconds=420,
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(SOURCE / 'inference_adk_qat_capture_run.py'),
                 '--spec', str(PREP / 'spec.json'), '--output', '{output}'],
        source_sha256={name: digest for name, digest in spec['source_sha256'].items()
                       if Path(name).is_relative_to(ROOT)} | {str(PREP / 'spec.json'): sha(PREP / 'spec.json')},
        decision=contract['reason'] + ' ' + contract['cost'])
    write(PREP / 'job.json', job)
    print(json.dumps(dict(preparation=str(PREP), pins=len(job['source_sha256']), label=job['label'])))


if __name__ == '__main__':
    prepare()
