"""Reconstruct only the exact frozen retrieval bytes with the original CPU generator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'benchmarks/inference_records/performance/e2b_qat_20261017/preparation'
WORK=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/frozen_quality_inputs_v697')
IMAGE='sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def write(path,value):
    with path.open('x') as stream:stream.write(json.dumps(value,indent=2)+'\n')


def worker(output):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not list(Path('/dev').glob('nvidia*'))
    from transformers import AutoTokenizer
    from inference_context_data import build
    tokenizer=AutoTokenizer.from_pretrained('/tokenizer',local_files_only=True)
    rows=[build(tokenizer,length,position,seed) for length in (1024,4096,31488)
          for position in (.1,.5,.9) for seed in (42,43)]
    path=output/'retrieval.jsonl'
    with path.open('x') as stream:stream.write(''.join(json.dumps(row)+'\n' for row in rows))
    expected='c30cc39d03444354acedbdd76ae9bb16c8db15ef00d3f0ada6b9dde5f9a21b1f'
    report=dict(passed=sha(path)==expected and len(rows)==18,path=str(path),bytes=path.stat().st_size,
        original_sha256=expected,reconstructed_sha256=sha(path),count=len(rows),
        original_generator_sha256=sha(Path(__file__).with_name('inference_context_data.py')),
        original_chat_prompt_source_sha256=sha(Path(__file__).with_name('inference_bench.py')),
        tokenizer_sha256=sha('/tokenizer/tokenizer.json'),GPU_devices_requested=False,
        no_weights_or_actor_or_grader_execution=True,
        scope='Original deterministic18rows, seeds, budgets, positions and JSON serialization. '
              'Only an exact match to the original frozen dataset SHA256 can be used. No cohort/reference replacement.')
    write(output/'retrieval_recovery.json',report)
    print(json.dumps(report));assert report['passed']


def run(output):
    output.mkdir(parents=True)
    spec=json.loads((HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/run_spec.json').read_text())
    config=json.loads((HERE/'native_MTP2_P32768_CG640_mem97_wm3_fd_v502_cache/prepared_sources/run-config.json').read_text())
    model=Path(config['model_dir']);tokenizer=WORK/'tokenizer_files';tokenizer.mkdir()
    files={}
    for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja','config.json'):
        source=model/name;assert sha(source)==spec['checkpoint_files'][name]['sha256']
        shutil.copyfile(source,tokenizer/name);files[name]=sha(tokenizer/name)
    name='e2b-frozen-retrieval-CPU-v697-'+str(os.getpid())
    command=['docker','run','--rm','--pull=never','--runtime=runc','--network=none','--name',name,
        '--read-only','--cap-drop=ALL','--user',f'{os.getuid()}:{os.getgid()}',
        '--cpus=1','--cpuset-cpus='+str(min(os.sched_getaffinity(0))),
        '--memory=2g','--memory-swap=2g','--pids-limit=64','--tmpfs','/tmp:rw,size=64m',
        '-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1',
        '-e','OPENBLAS_NUM_THREADS=1','-e','TOKENIZERS_PARALLELISM=false','-e','PYTHONDONTWRITEBYTECODE=1',
        '--mount',f'type=bind,src={Path(__file__).parent},dst={Path(__file__).parent},readonly',
        '--mount',f'type=bind,src={tokenizer},dst=/tokenizer,readonly',
        '--mount',f'type=bind,src={WORK},dst=/work','--entrypoint=/usr/bin/python3',IMAGE,
        '-B',str(Path(__file__)),'--worker','--output','/work']
    write(output/'launch.json',dict(command=command,tokenizer_files_sha256=files))
    try:
        with (output/'recovery.log').open('x') as stream:
            result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=240)
    finally:subprocess.run(['docker','rm','-f',name],capture_output=True,timeout=10)
    write(output/'completion.json',dict(exit_code=result.returncode,GPU_devices_requested=False))
    result.check_returncode()
    receipt=json.loads((WORK/'retrieval_recovery.json').read_text());assert receipt['passed']
    quality=json.loads((HERE/'quality_api6_b128_v16/run_spec.json').read_text())['quality']
    mapping={}
    for item in quality['datasets']:
        path=WORK/'retrieval.jsonl' if item['name']=='retrieval' else WORK/'data'/Path(item['path']).name
        assert sha(path)==item['sha256']
        mapping[item['name']]=dict(path=str(path),sha256=sha(path),original_path=item['path'],count=item['count'])
    write(HERE/'frozen_quality_inputs_v697/verified_paths.json',dict(passed=True,datasets=mapping,
        original_requests_sha256=quality['requests_sha256'],original_reference_sha256=quality['reference_sha256'],
        cohort_unchanged=True,source_sha256=sha(Path(__file__))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--worker',action='store_true')
    args=parser.parse_args();worker(args.output) if args.worker else run(args.output)
