"""Copy only public ADK package sources from the immutable serving image."""
import argparse
import json
import os
from pathlib import Path
import subprocess

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert args.output.resolve().is_relative_to('/alex/gemma_swe_artifacts')
    args.output.mkdir(parents=True)
    source = '''import hashlib,json
from pathlib import Path
base=Path('/opt/adk/lib/python3.12/site-packages/google/adk')
names=['apps/compaction.py','flows/llm_flows/compaction.py','flows/llm_flows/base_llm_flow.py',
       'apps/app.py','apps/llm_event_summarizer.py','flows/llm_flows/contents.py',
       'flows/llm_flows/context/contents.py','flows/llm_flows/context/_compaction.py','models/lite_llm.py']
rows=[]
for i,name in enumerate(names):
    p=base/name
    if i<3: assert p.is_file(),name
    if not p.is_file(): continue
    data=p.read_bytes();out=Path('/output/native_sources')/name
    out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(data)
    rows.append(dict(relative=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
assert sum(r['bytes'] for r in rows)<2*2**20
Path('/output/source_manifest.json').write_text(json.dumps(dict(passed=True,files=rows),indent=2)+'\\n')
'''
    name = f'e2b-adk-compaction-sources-{os.getpid()}'
    command = ['docker', 'run', '--rm', '--name', name, '--pull=never', '--runtime=runc',
        '--network=none', '--read-only', '--cap-drop=ALL', '--user', f'{os.getuid()}:{os.getgid()}',
        '--cpus=1', '--memory=256m', '--pids-limit=32',
        '--cpuset-cpus=' + ','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'NVIDIA_VISIBLE_DEVICES=void',
        '--mount', f'type=bind,src={args.output.resolve()},dst=/output',
        '--entrypoint=/usr/bin/python3', IMAGE, '-B', '-c', source]
    (args.output / 'launch.json').write_text(json.dumps(dict(command=command), indent=2) + '\n')
    try:
        with (args.output / 'source_copy.log').open('x') as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=30)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=15)
    print(json.dumps(json.loads((args.output / 'source_manifest.json').read_text())))
