"""Offline SASS spill placement; no CUDA module loading or lifetime-table claim."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT/'benchmarks/results/training_perf/small_sft70_20261016'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(text):
    instructions = []
    for line in text.splitlines():
        match = re.match(r'\s*/\*([0-9a-fA-F]+)\*/\s+(.*?);',line)
        if match:instructions.append((int(match[1],16),match[2]))
    assert instructions
    local = []
    branches = []
    for address,statement in instructions:
        operation = statement.split()[1 if statement.startswith('@') else 0]
        if operation.startswith(('LDL','STL')):
            width = re.search(r'\.(32|64|128)\b',operation)
            local.append(dict(address=address,operation=operation,bytes=int(width[1])//8 if width else 4,statement=statement))
        branch = re.search(r'\bBRA(?:\.[A-Z0-9]+)*\s+(0x[0-9a-fA-F]+)',statement)
        if branch and int(branch[1],16)<address:branches.append((int(branch[1],16),address))
    loops = []
    for begin,end in branches:
        selected = [row for row in local if begin<=row['address']<=end]
        loops.append(dict(begin=begin,end=end,span=end-begin,
            instruction_sites=sum(begin<=address<=end for address,_ in instructions),
            local_load_bytes_static_per_thread=sum(row['bytes'] for row in selected if row['operation'].startswith('LDL')),
            local_store_bytes_static_per_thread=sum(row['bytes'] for row in selected if row['operation'].startswith('STL')),
            local_instruction_sites=selected))
    loops.sort(key=lambda row:row['span'],reverse=True)
    return dict(instruction_sites=len(instructions),local_instruction_sites=local,backward_branches=loops,
        scope='Static SASS sites and backward-branch spans. Predication, actual trip counts and instruction execution frequency are not inferred. Source-annotated SASS and compiled loop structure must establish which span is the key loop before a hot-spill claim; no admission or speed gate changes from this summary alone.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--reuse-sm89-native',action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    executables = [Path('/usr/local/cuda-13/bin/cuobjdump'),Path('/usr/local/cuda-13/bin/nvdisasm')]
    report = dict(analysis_completed=False,tools={str(p):sha(p) for p in executables},rows=[],
        register_lifetime_listing=False,
        lifetime_limitation='The first audit retained an nvdisasm ELF-format/dataflow incompatibility. This audit uses instruction addresses and source annotations; lifetime tables are not requested or claimed.',
        scope='Read-only compile artifacts. No GPU query, module loading, context, runtime experiment, numerical or performance claim.')
    for arch in (89,120):
        for name,source in (
            ('native',OUTPUT/f'query-resident-forward-offline-v1/sm{arch}-control'),
            ('shared_M64',OUTPUT/f'gluon-native-query-CPU-v1/offline/sm{arch}')):
            cubin = source/'forward.cubin'
            folder = args.output/f'sm{arch}-{name}'
            folder.mkdir()
            commands = [
                ([str(executables[0]),'-sass',str(cubin)],'sass'),
                ([str(executables[1]),'-gi',str(cubin)],'source.sass'),
            ]
            reused = args.reuse_sm89_native and arch==89 and name=='native'
            if reused:
                queue = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
                prior = json.loads((queue/'small-sft70-attention-register-audit-CPU-20261018-v1/job.json').read_text())
                assert prior['source_sha256'][str(cubin)]==sha(cubin)
                previous = OUTPUT/'attention-register-audit-v1/sm89-native'
                for suffix in ('sass','sass.stderr','source.sass','source.sass.stderr'):
                    (folder/suffix).write_bytes((previous/suffix).read_bytes())
            else:
                for command,suffix in commands:
                    result = subprocess.run(command,capture_output=True,text=True,timeout=10)
                    (folder/suffix).write_text(result.stdout)
                    (folder/(suffix+'.stderr')).write_text(result.stderr)
                    assert result.returncode==0,result.stderr
            row = dict(arch=arch,case=name,cubin_sha256=sha(cubin),compiled_resources=json.loads((source/'result.json').read_text()),
                reused_successful_disassembly=reused,summary=summarize((folder/'sass').read_text()))
            (folder/'summary.json').write_text(json.dumps(row,indent=2)+'\n')
            report['rows'].append(row)
            (args.output/'partial.json').write_text(json.dumps(report,indent=2)+'\n')
    size = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())
    assert size<64*2**20
    report.update(analysis_completed=True,output_bytes=size)
    (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(analysis_completed=True,cases=len(report['rows']),output_bytes=size)),flush=True)
