"""Freeze concrete parallel commands; preserve prior CPU7 and namespace CPU2 proofs."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
REPORTS = LAB / 'reports'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def publish(name, value):
    path = REPORTS / name
    with path.open('x') as stream: stream.write(json.dumps(value, sort_keys=True, indent=2) + '\n')
    return {'path': str(path), 'sha256': sha(path)}


def main():
    old = load(REPORTS / 'postupdate26_parallel_conditional_CPU_handoff_v1.json')
    entries = []
    for entry in old['actors']:
        label = entry['hardware']; task = entry['task_number']
        candidate = load(entry['CPU_candidate']['path'])
        sources = candidate['source_sha256']
        sources[str(Path(__file__).relative_to(ROOT))] = sha(__file__)
        for path in (Path(entry['CPU_candidate']['path']), REPORTS / 'postupdate26_parallel_conditional_CPU_handoff_v1.json'):
            sources[str(path.relative_to(ROOT))] = sha(path)
        for relative, expected in sources.items():
            if sha(ROOT / relative) != expected: raise RuntimeError('Source changed: ' + relative)
        probe = candidate['sync_probe']
        probe['root_command'] = [str(ROOT / 'benchmarks/.venv/bin/python'), probe['entry'], '--manifest', probe['manifest']]
        candidate['validation']['arm_order'] = [[row['instance_id'],row['arm']] for row in candidate['validation']['commands']]
        candidate['kind'] = 'postupdate26_parallel_' + label + '_CPU_candidate_v2'
        candidate['source_count'] = len(sources)
        actor = candidate['actor']; commands = candidate['validation']['commands']
        expected_port = '8026' if label == '5090' else '8027'
        assert actor['argv'][actor['argv'].index('--port') + 1] == expected_port
        assert actor['root_command'][-2] == actor['entry']
        assert probe['root_command'][1] == probe['entry'] and probe['root_command'][3] == probe['manifest']
        assert len(commands) == 2 and {row['arm'] for row in commands} == {'base','candidate'}
        assert all(row['task_number'] == task for row in commands)
        assert len({row['seed'] for row in commands}) == 1
        for row in commands:
            args = row['argv']
            assert args[args.index('--base-url')+1] == 'http://127.0.0.1:'+expected_port+'/v1'
            assert args[args.index('--server-config')+1] == str(LAB / 'experiments' / actor['id'] / 'server_config.json')
            assert args[args.index('--context')+1] == '32768'
        candidate_binding = publish('postupdate26_parallel_' + label + '_CPU_candidate_v2.json',candidate)
        template = load(entry['root_binding_template']['path'])
        template.update(kind='postupdate26_parallel_' + label + '_root_binding_template_v2', CPU_candidate=candidate_binding, source_sha256={**sources,str(Path(candidate_binding['path']).relative_to(ROOT)):candidate_binding['sha256']})
        manifest = template['sync_probe_manifest_template']
        manifest['id'] = probe['id']
        manifest['source_sha256'] = template['source_sha256']
        manifest['server_config_sha256'] = '__ACTUAL_' + actor['id'] + '_SERVER_CONFIG_SHA256__'
        template['sync_probe_command_argv'] = probe['root_command']
        template['source_count'] = len(template['source_sha256'])
        closure = publish('postupdate26_parallel_' + label + '_root_launch_closure_v2.json', {'kind':'postupdate26_parallel_' + label + '_root_launch_closure_v2','CPU_candidate':candidate_binding,'source_sha256':template['source_sha256'],'source_count':template['source_count'],'runtime_admission':False,'optimizer_admission':False,'status':'CPU7_and_namespace_CPU2_reused_concrete_dispatch_guards_pass_no_actions'})
        template['root_launch_closure'] = closure
        template['source_sha256'][str(Path(closure['path']).relative_to(ROOT))] = closure['sha256']
        template['source_count'] = len(template['source_sha256'])
        assert all('8023' not in value for value in probe['root_command'])
        template_binding = publish('postupdate26_parallel_' + label + '_root_binding_template_v2.json', template)
        entries.append({**entry,'CPU_candidate':candidate_binding,'root_binding_template':template_binding,'sync_probe':probe})
    final = {**old,'kind':'postupdate26_parallel_conditional_CPU_handoff_v2','actors':entries,'concrete_dispatch_checks':'pass; exact actor/probe entry/port/manifest and same-hardware seeded pair, disjoint namespace and GPU sets','immutable_v1_namespace_and_CPU_proofs_preserved':True,'resource_phase_scope':'160GiB/16CPU actors +4GiB/2CPU sync before episodes; then160GiB/16CPU actors +24GiB/8CPU two bounded episodes. Root acquires actual leases.'}
    print(json.dumps(publish('postupdate26_parallel_conditional_CPU_handoff_v2.json',final)))


if __name__ == '__main__': main()
