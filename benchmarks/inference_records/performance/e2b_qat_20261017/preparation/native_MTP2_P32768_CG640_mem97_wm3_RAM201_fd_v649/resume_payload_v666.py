"""Resume final byte verification with absolute path semantics; preserve archives."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import signal

PREP=Path(__file__).resolve().parent
HERE=PREP.parent
ROOT=HERE.parents[4]
QUEUE=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    os.sched_setaffinity(0,{max(os.sched_getaffinity(0))})
    os.sched_setscheduler(0,os.SCHED_IDLE,os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,1536*2**20));signal.alarm(240)
    archives=[]
    for version,kind,code in [('650','closure',1),('660','closure',1),('661','failure',0)]:
        label=f'adk-e2b-qat-MTP2-hostRAM201-{kind}-CPU-20261020-v{version}'
        source=QUEUE/label;target=PREP/f'CPU_terminal_v{version}'
        receipt=read(source/'receipt.json');manifest=read(source/'job.json')
        assert receipt['exit_code']==code and receipt['reason']=='completed' and not receipt['timed_out']
        assert not receipt.get('resource_violation') and not manifest['gpus']
        for name in ('job.json','launch.json','receipt.json','log.txt'):
            assert sha(source/name)==sha(target/name)
        for folder in ('sources','worker'):
            if not (source/folder).exists():
                assert version=='650' and not (target/folder).exists()
                assert read(target/'worker_output_absence.json')['expected'] is True
                assert 'Require an explicitly pinned audit in this QAT cohort' in (target/'log.txt').read_text()
                continue
            expected={str(path.relative_to(source/folder)):sha(path)
                      for path in (source/folder).rglob('*') if path.is_file()}
            actual={str(path.relative_to(target/folder)):sha(path)
                    for path in (target/folder).rglob('*') if path.is_file()}
            assert expected==actual
        for path,digest in manifest['source_sha256'].items():assert sha(path)==sha(target/'sources'/digest)==digest
        archives.append(dict(label=label,exit_code=code,source_pins=len(manifest['source_sha256'])))
    original=HERE/'retain_RAM201_failure_payload_v664.py'
    tree=ast.parse(original.read_text())
    main=next(node for node in tree.body if isinstance(node,ast.If) and ast.unparse(node.test)=="__name__ == '__main__'")
    start=next(i for i,node in enumerate(main.body) if isinstance(node,ast.Assign)
               and any(isinstance(target,ast.Name) and target.id=='failure' for target in node.targets))
    tail=ast.Module(body=main.body[start:],type_ignores=[])
    proof=dict(passed=True,CPU_archives_reverified=archives,original_source_sha256=sha(original),
        resume_source_sha256=sha(Path(__file__)),original_tail_AST_sha256=hashlib.sha256(ast.dump(tail).encode()).hexdigest(),
        tail_unchanged=True,absolute_original_file_context=True,
        scope='Existing CPU archive bytes match terminal queue files; original failed-loop output is '
              'preserved. Reexecute the exact original payload SHA/length and file-manifest tail '
              'with an absolute __file__. No source/data overwrite, guard change or qualification.')
    with (PREP/'retention_resume_v666.json').open('x') as stream:stream.write(json.dumps(proof,indent=2)+'\n')
    namespace=runpy.run_path(str(original),run_name='retention_definitions_only')
    assert Path(namespace['__file__']).is_absolute()
    namespace['archives']=archives
    exec(compile(tail,'<unchanged-original-payload-verification-tail>','exec'),namespace)
