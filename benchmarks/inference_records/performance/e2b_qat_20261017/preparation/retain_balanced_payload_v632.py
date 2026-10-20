"""Reuse full SHA/length inference retention for the completed unequal-lane screen."""
import ast
import hashlib
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
PREP=HERE/'native_MTP2_balanced144_112_fd_v622'


def sha(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    original=HERE/'retain_failed_profile_v613.py';source=original.read_text();changes=[]
    def replace(old,new):
        global source
        count=source.count(old);assert count>0,old
        source=source.replace(old,new);changes.append([old,new,count])
    replace('native_current_graphnode_nsys5_fd_v597','native_MTP2_balanced144_112_fd_v622')
    begin=source.index('    for version,label,code in [')
    end=source.index('        source=QUEUE/label;',begin)
    replace(source[begin:end],"    for version,label,code in [('624','adk-e2b-qat-MTP2-balanced144-112-closure-CPU-20261020-v624',0)]:\n")
    replace('        assert target.is_dir()','        target.mkdir()')
    begin=source.index("    failure=read(PREP/'closed_failure_v599.json')")
    end=source.index('    snapshots=',begin)
    replace(source[begin:end],'''    closed=read(PREP/'closed_audit_v622.json')
    assert closed['valid_short_screen'] and not closed['sustained_600seconds']
    assert closed['actual_actor_batches']==[144,144,112,112,112,144]
    assert not closed['paired_quality_passed']
    run=Path(closed['run'])
    records=[BASE/'runs_native_MTP2_balanced144_112_fd_v622'/run.name]
    indices=[read(record/'episode_evidence_index.json') for record in records]
    attempts=indices[0]['attempts']
''')
    replace("attempts=failure['retained_attempts']",'attempts=attempts')
    replace('complete_evidence_file_manifest_v613.json','complete_evidence_file_manifest_v632.json')
    replace("scope='Every completed/partial failed-profile inference payload and ordered chunk verified by SHA256/length; '\n              'original strict timing rejection and complete CPU sources/logs retained. No repaired window, '\n              'positive profile qualification, performance or quality claim. Raw traces stay on Alex.'",
            "scope='Every completed/partial unequal-lane inference payload and ordered chunk verified by SHA256/length; '\n              'original valid short-screen audit and complete CPU sources/logs retained. This screen is below '\n              'the uniform128 MFU control and is not promoted. No sustained performance or quality claim.'")
    inverse=source
    for old,new,count in reversed(changes):
        assert inverse.count(new)==count,(new,inverse.count(new),count)
        inverse=inverse.replace(new,old)
    assert inverse==original.read_text();ast.parse(source)
    target=HERE/'retain_balanced_payload_generated_v632.py'
    with target.open('x') as stream:stream.write(source)
    with (PREP/'payload_derivation_v632.json').open('x') as stream:
        stream.write(json.dumps(dict(passed=True,source=str(original),source_sha256=sha(original),
            target=str(target),target_sha256=sha(target),exact_source_inverse=True,changes=changes),indent=2)+'\n')
    runpy.run_path(str(target),run_name='__main__')
