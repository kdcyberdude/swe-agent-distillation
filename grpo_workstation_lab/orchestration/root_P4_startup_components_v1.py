"""ROOT one-time verified P4 resume to parallel serving and bounded GPU5 tests."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / 'experiments/RESUMNATIVEK6RESTOREV6P4'
TENSOR = '42b68a3436c33f272c0c0503c782c65d3b221a01734ef27a70ad44c3053cdbad'


def pinned(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError('Exact sealed input changed: ' + str(path))
    return path


def run(argv, label):
    result = subprocess.run(argv, cwd=LAB.parent, env=os.environ.copy(),
        capture_output=True, text=True, timeout=300)
    path = OUT / ('root_startup_' + label + '_execution_v1.json')
    with path.open('x') as stream:
        json.dump({'UTC': datetime.now(timezone.utc).isoformat(), 'argv': argv,
            'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr}, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'event': label, 'exit_code': result.returncode, 'receipt': str(path)}), flush=True)
    if result.returncode:
        raise RuntimeError('Preserve failed boundary and inspect: ' + label)


def wait_terminal(out, deadline_seconds, delay):
    owner = json.loads((out / 'parent_owned_v1.json').read_text())
    deadline = time.monotonic() + deadline_seconds
    while True:
        query = subprocess.run(['systemctl', '--user', 'show', owner['unit'],
            '--property=ActiveState,MainPID,InvocationID'], capture_output=True, text=True, timeout=8, check=True)
        properties = dict(line.split('=', 1) for line in query.stdout.splitlines())
        if properties['ActiveState'] != 'active':
            if properties['MainPID'] != '0' or properties['InvocationID'] not in ('', owner['invocation_id']):
                raise RuntimeError('Unexpected replacement owner at terminal boundary')
            return  # Exact original closure validates worker results, epochs and natural terminal.
        if properties['MainPID'] != str(owner['main_pid']) or properties['InvocationID'] != owner['invocation_id']:
            raise RuntimeError('Exact active owner changed')
        if time.monotonic() > deadline:
            raise RuntimeError('Bounded natural-terminal wait expired; no automatic signals')
        time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--graph-review-sha')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'GPU_actions': 0, 'service_actions': 0})); return
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('ROOT controller must have CUDA hidden')
    fresh = pinned(LAB / 'orchestration/root_close_actual_P4_fresh_restore_v1.py',
        '1e2257b5920896b4c92acc41a5178b9fdca1407461921bc32457deeb39f9f588')
    owner = json.loads((OUT / 'parent_owned_v1.json').read_text())
    if (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) != (
            585920, 7165738, 'e546ca7efd8942bf8304880304fe8e85'):
        raise RuntimeError('Exact actual P4 fresh owner required')
    wait_terminal(OUT, 1800, 10)
    run(['/usr/bin/python3', str(fresh), '--execute'], 'fresh_P4_close')
    summary = json.loads((LAB / 'reports/actual_fourth_native_update_export_fresh_resume_v1.json').read_text())
    if not (summary['status'] == 'pass' and summary['adapter_tensor_sha256'] == TENSOR
            and summary['campaign_training_iterations_complete'] == summary['campaign_optimizer_updates_complete'] == 4
            and summary['all6_fresh_resume_exact'] is True):
        raise RuntimeError('Actual complete fourth cycle must qualify serving')
    template = json.loads(pinned(LAB / 'reports/future_original_V6_native_p4_PP1_pool_group5_ROOT_argv_template_v1.json',
        '784aa18ef96c3ed0838d30f3079e35e66572c37789902b2686889a1c7b8e55dd').read_text())
    actors = [[TENSOR if value == '<ACTUAL_QUALIFIED_P4_ADAPTER_TENSOR_SHA>' else value for value in argv]
        for argv in template['ROOT_restart_argv_template']]
    for index, label in ((0, 'actor_A'), (1, 'actor_B'), (3, 'frozen')):
        run(actors[index], label)
    closure = pinned(LAB / 'orchestration/root_close_actual_MLP_components_v1.py',
        '527e48a632d63855fc2f021cea4a69e2d6648e15d3963e861195ed8e17b52ca2')
    components = [
        ('persistent', 'PERSISTENTMLPVJPCOMPONENT5090V1', 'launch_persistent_MLP_input_vjp_component_parent_v1.py',
         'persistent_MLP_input_vjp_component_v1', '5571fc8862bcde6de1fdcd0cb53a624ff604a7008ef778a991aa06eeca3d2bbf',
         '11834e84a24608e53481ea847e070a4ffe5584fb1ae62af2ea5cab009c689ec4'),
        ('mlp', 'MLPDENSECACHEACTUAL5090V1', 'launch_actual_MLP_dense_cache_BCB_parent_v3.py',
         'actual_MLP_dense_cache_BCB_v3', '94164ae0c98844ac606ea762bedd45ead8392c4b495df9ca5bd38b99e920ae1a',
         'f2e4fd01cc5f1516e71aacd7391976691a5fc613120f4310470f9c216d4c3ab5')]
    if args.graph_review_sha:
        components.append(('graph', 'ATTENTIONINNERGRAPH5090V1', 'launch_attention_inner_FW_VJP_graph_component_parent_v1.py',
            'attention_inner_FW_VJP_graph_component_v1', '91461b6c4551bc29540cf779dc289411cb41a00ada49cbadfd89e17b5c3649ae', args.graph_review_sha))
    for label, ident, entry, packet, packet_sha, review_sha in components:
        pinned(LAB / 'reports' / (packet + '_CPU_candidate.json'), packet_sha)
        review = pinned(LAB / 'reports' / (packet + '_independent_source_review.json'), review_sha)
        run(['/usr/bin/python3', str(LAB / 'orchestration' / entry), '--execute', '--packet-sha', packet_sha,
            '--review', str(review), '--review-sha', review_sha], label + '_launch')
        wait_terminal(LAB / 'experiments' / ident, 390, 2)
        if label == 'graph':
            graph_close = pinned(LAB / 'orchestration/root_close_actual_attention_graph_component_v1.py',
                '7b4165a8aeb49a02397a954dad13d5b97f22128848841ef97311a842b681f228')
            argv = ['/usr/bin/python3', str(graph_close), '--execute']
        else:
            argv = ['/usr/bin/python3', str(closure), label, '--execute']
        run(argv, label + '_close')
    run(actors[2], 'actor_C')
    print(json.dumps({'status': 'original_P4_pool_loading_all_GPUs', 'ready_for_original_warm_qualification': True}), flush=True)


if __name__ == '__main__':
    main()
