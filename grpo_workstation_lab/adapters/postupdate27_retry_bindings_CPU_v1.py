"""Additive 26B export/restore27 bindings; no model or external actions."""
import ast
import copy
import hashlib
import importlib
import json
from pathlib import Path
import re
import sys

R = Path(__file__).resolve().parents[2]
G, A, D = R/'grpo_workstation_lab', R/'grpo_workstation_lab/adapters', R/'grpo_workstation_lab/reports'
sys.path[:0] = [str(A), str(G/'orchestration')]


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def create(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream: stream.write(value)
    return path
def binding(path): return {'path':str(path), 'sha256':sha(path)}
def publish(name, value):
    return binding(create(D/name, json.dumps(value, sort_keys=True, indent=2)+'\n'))
def namespace(text):
    for old,new in (('postupdate26','postupdate27'),('POSTUPDATEACTOR26','POSTUPDATEACTOR27'),('POSTUPDATESYNCPROBE26','POSTUPDATESYNCPROBE27'),('POSTUPDATEPAIREDVALIDATION26','POSTUPDATEPAIREDVALIDATION27'),('POSTUPDATEPAIR26','POSTUPDATEPAIR27'),('postupdatesyncprobe26','postupdatesyncprobe27'),('postupdateactor26','postupdateactor27'),('grpo-postup26','grpo-postup27'),('K6ENGINEERINGUPDATE26A','K6ENGINEERINGUPDATE26B'),('K6ENGINEERINGRESTOREONLY26','K6ENGINEERINGRESTOREONLY27')):
        text = text.replace(old,new)
    return text
def remap(value):
    if isinstance(value,str): return namespace(value)
    if isinstance(value,list): return [remap(row) for row in value]
    if isinstance(value,dict): return {key:remap(row) for key,row in value.items()}
    return value


def main():
    old = load(D/'postupdate26_parallel_conditional_CPU_handoff_v2.json')
    update = load(D/'qatrecomputed_engineering_update_v27_CPU_candidate.json')
    restore = load(D/'k6_engineering_restore_only_v27_CPU_candidate.json')
    assert update['runtime_contract'] == restore['runtime_contract']
    files = []
    plain = ['controls_v1.py','tmp_v1.py','resident_hook_v1.py','activation_site_v1/sitecustomize.py','capture_runner_v1.py','4090_tmp_v1.py','4090_activation_site_v1/sitecustomize.py','sync_probe_v2.py','4090_sync_probe_v1.py','pair_entry_v1.py']
    for suffix in plain:
        original = A/('postupdate26_'+suffix)
        files.append(create(A/('postupdate27_'+suffix), namespace(original.read_text())))
    for suffix in ('actor_launcher_v2.py','4090_actor_launcher_v1.py'):
        original = A/('postupdate26_'+suffix)
        text = namespace(original.read_text())
        def repin(match):
            path = R/match.group(1)
            return repr(match.group(1))+': '+repr(sha(path))
        text = re.sub(r"'(grpo_workstation_lab/adapters/postupdate27[^']+)': '[0-9a-f]{64}'",repin,text)
        tree = ast.parse(text)
        node = next(row for row in tree.body if isinstance(row,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='PINNED_SHA256' for target in row.targets))
        lines = text.splitlines(keepends=True)
        supplemental = [A/'qatrecomputed_engineering_update_v27.py',A/'k6_engineering_restore_only_v27.py',D/'qatrecomputed_engineering_update_v27_CPU_candidate.json',D/'k6_engineering_restore_only_v27_CPU_candidate.json']
        lines.insert(node.end_lineno-1,''.join('    '+repr(str(path.relative_to(R)))+': '+repr(sha(path))+',\n' for path in supplemental))
        files.append(create(A/('postupdate27_'+suffix), ''.join(lines)))
    checks = []
    import torch
    for suffix in ('actor_launcher_v2','4090_actor_launcher_v1'):
        actor = importlib.import_module('postupdate27_'+suffix)
        previous = importlib.import_module('postupdate26_'+suffix)
        assert actor.argv() == remap(previous.argv())
        assert actor.launch_env({}) == remap(previous.launch_env({}))
        assert actor.controls.UPDATED == G/'experiments/K6ENGINEERINGUPDATE26B/updated'
        assert actor.controls.RESTORE == G/'experiments/K6ENGINEERINGRESTOREONLY27'
        assert actor.controls.POLICY_VERSION == 'engineering26-p1'
        for name in ('require_restored_export','plan'):
            assert getattr(actor,name).__code__.co_code == getattr(previous,name).__code__.co_code
            assert getattr(actor,name).__code__.co_consts == getattr(previous,name).__code__.co_consts
        actor.verify_sources()
    checks.append({'check':'unchanged actor argv/math/source/runtime and all6 restore gate with explicit26B/restore27 namespaces','status':'pass'})
    for suffix in ('sync_probe_v2','4090_sync_probe_v1','resident_hook_v1','capture_runner_v1'):
        original = A/('postupdate26_'+suffix+'.py')
        new = A/('postupdate27_'+suffix+'.py')
        assert new.read_text() == namespace(original.read_text())
        ast.parse(new.read_text())
    assert not torch.cuda.is_initialized()
    checks.append({'check':'all3PP native/raw-score/active GPU A-scaledB and HTTP capture code exact namespace transform; original CPU7 reused','status':'pass'})
    proof = publish('postupdate27_retry_namespace_focused_CPU_checks_v1.json',{'kind':'postupdate27_retry_namespace_focused_CPU_checks_v1','status':'pass','CUDA_initialized':False,'checks':checks,'GPU_HTTP_Docker_systemd_or_lease_actions':False,'reused_CPU7':load(old['actors'][0]['CPU_candidate']['path'])['CPU_checks'],'runtime_contract_unchanged':True,'checked_additive_source_sha256':{str(path.relative_to(R)):sha(path) for path in files}})
    sources = dict(update['source_sha256'])
    sources.update(restore['restore_source_additions_sha256'])
    for entry in old['actors']:
        previous = load(entry['CPU_candidate']['path'])
        for relative,digest in previous['source_sha256'].items():
            assert relative not in sources or sources[relative] == digest
            sources[relative] = digest
        for row in (entry['CPU_candidate'],entry['root_binding_template']): sources[str(Path(row['path']).relative_to(R))] = row['sha256']
    for path in [*files,Path(__file__),D/'postupdate26_parallel_conditional_CPU_handoff_v2.json',D/'qatrecomputed_engineering_update_v27_CPU_candidate.json',D/'k6_engineering_restore_only_v27_CPU_candidate.json',Path(proof['path'])]: sources[str(path.relative_to(R))] = sha(path)
    entries = []
    for entry in old['actors']:
        label = entry['hardware']; candidate = load(entry['CPU_candidate']['path'])
        for key in ('actor','sync_probe','validation'): candidate[key] = remap(candidate[key])
        candidate.update(kind='postupdate27_parallel_'+label+'_CPU_candidate_v1',source_sha256=sources,source_count=len(sources),namespace_focused_CPU_checks=proof,status='CPU7_reused_retry_namespace_CPU2_pass_no_actions',updated_export_path=str(G/'experiments/K6ENGINEERINGUPDATE26B/updated'),zero_step_restore_path=str(G/'experiments/K6ENGINEERINGRESTOREONLY27'),immutable_retry_update_candidate=binding(D/'qatrecomputed_engineering_update_v27_CPU_candidate.json'),immutable_retry_restore_candidate=binding(D/'k6_engineering_restore_only_v27_CPU_candidate.json'))
        candidate['execution_gates'] = [line.replace('restore26','restore27').replace('update26 runtime','unchanged engineering26 runtime') for line in candidate['execution_gates']]
        cb = publish('postupdate27_parallel_'+label+'_CPU_candidate_v1.json',candidate)
        template = load(entry['root_binding_template']['path'])
        for key in ('actor_command_argv','paired_validation_commands','sync_probe_command_argv','sync_probe_manifest_path','sync_probe_manifest_template'): template[key] = remap(template[key])
        template.update(kind='postupdate27_parallel_'+label+'_root_binding_template_v1',CPU_candidate=cb,namespace_focused_CPU_checks=proof,source_sha256={**sources,str(Path(cb['path']).relative_to(R)):cb['sha256']},required_actual_receipts_before_template_authorization=candidate['execution_gates'])
        template['source_count'] = len(template['source_sha256'])
        template['sync_probe_manifest_template']['source_sha256'] = template['source_sha256']
        template['root_launch_closure'] = {'scope':'unchanged original26 root launcher/CPU4 plus additive27 controller checks; no runtime admission'}
        tb = publish('postupdate27_parallel_'+label+'_root_binding_template_v1.json',template)
        entries.append({**entry,'CPU_candidate':cb,'root_binding_template':tb,'actor':candidate['actor'],'sync_probe':candidate['sync_probe']})
    final = copy.deepcopy(old)
    final.update(kind='postupdate27_parallel_conditional_CPU_handoff_v1',status='original_CPU7_and_namespace2_reused_explicit26B_retry_binding_CPU2_pass_no_actions',actors=entries,namespace_CPU_checks=proof,source_count=len(sources),immutable_original26_handoff=binding(D/'postupdate26_parallel_conditional_CPU_handoff_v2.json'),updated_export_path=str(G/'experiments/K6ENGINEERINGUPDATE26B/updated'),zero_step_restore_path=str(G/'experiments/K6ENGINEERINGRESTOREONLY27'),quality_pairs_deferred_until_cycle_and_time_available=True)
    hb = publish('postupdate27_parallel_conditional_CPU_handoff_v1.json',final)
    controller = (G/'orchestration/launch_postupdate26_parallel_parent_v1.py').read_text()
    controller = namespace(controller).replace('postupdate27_parallel_conditional_CPU_handoff_v2.json','postupdate27_parallel_conditional_CPU_handoff_v1.json').replace(old_sha := sha(D/'postupdate26_parallel_conditional_CPU_handoff_v2.json'),hb['sha256'])
    cp = create(G/'orchestration/launch_postupdate27_parallel_parent_v1.py',controller)
    test = namespace((G/'tests/test_postupdate26_parallel_parent_v1.py').read_text())
    testpath = create(G/'tests/test_postupdate27_parallel_parent_v1.py',test)
    print(json.dumps({'handoff':hb,'controller':binding(cp),'focused_CPU2':proof,'test':str(testpath),'CPU_controller_packet_pending':True}))


if __name__ == '__main__':main()
