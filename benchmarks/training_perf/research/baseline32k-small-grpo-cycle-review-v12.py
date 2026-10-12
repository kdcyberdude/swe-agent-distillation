"""Independent root source/content review for the held fresh TRAIN47 cycle."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-small-grpo-cycle-'
OUTPUT = HERE/(PREFIX+'review-v12.json')


def read(path):
    return json.loads(Path(path).read_text())


def check():
    assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20)); signal.alarm(60)
    assert not OUTPUT.exists()
    began=time.monotonic();prep_path=HERE/(PREFIX+'preparation-v12.json');prep=read(prep_path)
    assert prep['default_off'] and not prep['dispatch_allowed'] and not prep['source_review_passed']
    assert prep['task_number']==47 and prep['task_id']=='requests_7328'
    proof_path=HERE/(PREFIX+'integration-proof-v12.json');proof=read(proof_path)
    assert proof['passed'] and proof['controller_public_interface_passed'] and not proof['root_dispatch_authority']
    assert proof['exact_consumed_task_numbers']==[31,40,43,46] and not proof['prior_actor_rows_reused']
    assert proof['actual_parent_learner_child_path']==str(HERE/(PREFIX+'learner-v12.py'))
    assert proof['actual_launcher_entry_path']==str(HERE/(PREFIX+'entry-v12.py'))
    assert proof['authority_GPU_Docker_framework_network_calls']==0 and proof['proof_source_inverse_verified']
    binding=prep['baseline_binding'];assert 'resume_epoch' not in binding
    assert binding['prior_zero_skip']==proof['prior_zero_skip'] and binding['prior_zero_skip']['optimizer_steps']==0
    assert binding['collector_process_timeout_seconds']==360 and binding['original_diagnostic_episode_timeout_seconds']==120
    content=read(prep['current_content']['path'])
    assert content['current_boot_id']==Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for name in ('model','adapter'):
        row=content[name];stat=Path(row['path']).stat()
        assert [stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==row['stat']
    sources=dict(prep['source_sha256'])
    for path in (prep_path,Path(__file__).resolve(),HERE/(PREFIX+'admit-v12.py')):
        sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(sources)==502
    total=0;python_files=0
    for name,expected in sources.items():
        path=Path(name);before=path.stat();total+=before.st_size
        assert total<2*2**30 and time.monotonic()-began<55
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda:stream.read(2**20),b''):digest.update(chunk)
        after=path.stat()
        assert [before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns]==[after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns]
        assert digest.hexdigest()==expected,name
        if path.suffix=='.py' and not path.is_relative_to(HERE.parents[1]/'results'):
            ast.parse(path.read_text(),filename=name);python_files+=1
    path=HERE/(PREFIX+'admit-v12.py')
    spec=importlib.util.spec_from_file_location('_root47_held_source_inverse',path)
    authority=importlib.util.module_from_spec(spec);spec.loader.exec_module(authority)
    held=authority.prepared()
    assert held.__name__=='admit' and held.__globals__['write'] is authority.write
    assert not any((HERE/(PREFIX+leaf+'-v12.json')).exists() for leaf in ('owners','authority','packet','manifest'))
    result=dict(source_review_passed=True,blockers=[],root_authorized_once=False,
        checked_at_UTC=datetime.now(timezone.utc).isoformat(),reviewed_source_sha256=sources,
        actual_source_bytes_read=total,source_count=len(sources),Python_AST_checks=python_files,
        current_content_model_adapter_stat_join_passed=True,model_payload_reads=0,
        task_number=47,task_id='requests_7328',exact_consumed_task_numbers=[31,40,43,46],
        original_actor_learner_objective_and_quality_guards_preserved=True,
        original_root_authority_AST_inverse_passed=True,original_resume_epoch_absence_guard_preserved=True,
        numerical_qualified=False,pilot_training_quality_qualified=False,broader_quality_qualified=False,
        GPU_Docker_framework_network_authority_calls=0,seconds=time.monotonic()-began,
        scope='Fresh exact full source-map hashes and actual routing/source inverse; retained current model content witness reused through unchanged stat identity. Separate from fresh owner/lease/root admission and from numerical/training qualification.')
    with OUTPUT.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(passed=True,source_count=len(sources),bytes_read=total,seconds=result['seconds'],review=str(OUTPUT))))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true')
    if parser.parse_args().check:check()
    else:print('{"default_off":true,"GPU_Docker_framework_authority_calls":0}')
