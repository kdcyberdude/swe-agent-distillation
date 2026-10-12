"""Default-off TP2/K6 source boundary; not runtime authority or a resident proof.

Only stdlib imports. Root may embed these functions in a separately reviewed
parent after implementing actual TP2 resident/current-density producers.
"""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
SOURCE = ROOT / 'grpo_workstation_lab/orchestration/single5090_native_policy_actor_parent_v1.py'
SOURCE_SHA = '38e2bbad84bfd26d48f53169ac58b6c3e32f3f2247b2d8b51eb04b1f1fcabf80'
OWNER_KEYS = ('unit', 'main_pid', 'main_start_ticks', 'invocation_id', 'control_group')
WORKER_KEYS = ('pid', 'start_ticks', 'boot_id', 'control_group', 'invocation_id', 'gpu_uuid', 'tp_rank', 'pp_rank')


def require(value, message):
    if not value:
        raise ValueError(message)


def actor_argv(raw, identity, port, policy):
    """Preserve every original option except TP1->TP2 and maxseq1->6."""
    require(len(raw) == 17475 and hashlib.sha256(raw).hexdigest() == SOURCE_SHA,
            'Exact frozen native parent bytes required')
    require(type(identity) is str and identity.startswith('RESUMHEADTP2')
            and identity.isalnum() and len(identity) <= 64, 'Distinct TP2 actor identity')
    require(type(port) is int and 1024 <= port <= 65535, 'Concrete native port')
    require(policy == {'policy_version': 'base'}, 'This first screen is original BASE only')
    tree = ast.parse(raw)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'actor_argv']
    require(len(nodes) == 1, 'One frozen argv factory')
    ns = dict(ROOT=ROOT, MODEL=ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct', IDENT=identity, PORT=port)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), ns)
    original = ns['actor_argv'](policy)
    result = list(original)
    for key, before, after in (('--tensor-parallel-size', '1', '2'), ('--max-num-seqs', '1', '6')):
        require(result.count(key) == 1 and result[result.index(key) + 1] == before, 'Exact argv seam')
        result[result.index(key) + 1] = after
    inverse = list(result)
    for key in ('--tensor-parallel-size', '--max-num-seqs'):
        inverse[inverse.index(key) + 1] = '1'
    require(inverse == original, 'Whole native argv inverse')
    return result


def worker_join(owner, workers, uuids, live_owner, live_worker):
    """Call actual root-owned identity providers; metadata flags cannot replace them.

    Worker provider must independently join pid/starttime/cgroup/boot/invocation
    and UUID to the live child, without using these supplied rows as its source.
    No source-only test of this function earns a live ownership witness.
    """
    require(callable(live_owner) and callable(live_worker), 'Actual identity providers required')
    require(type(uuids) is list and len(uuids) == len(set(uuids)) == 2
            and all(type(u) is str and u.startswith('GPU-') for u in uuids), 'Two distinct leased UUIDs')
    actual_owner = live_owner()
    require({k: actual_owner[k] for k in OWNER_KEYS} == {k: owner[k] for k in OWNER_KEYS},
            'Original API owner changed')
    require(len(workers) == 2 and len({w['pid'] for w in workers}) == 2, 'Two distinct native workers')
    for rank, row in enumerate(workers):
        require(type(row['pid']) is int and row['pid'] > 1
                and type(row['start_ticks']) is int and row['start_ticks'] > 0,
                'Concrete worker process identity')
        require(row['tp_rank'] == rank and row['pp_rank'] == 0 and row['gpu_uuid'] == uuids[rank],
                'Exact TP rank and UUID ordering')
        require(row['invocation_id'] == owner['invocation_id'] and row['control_group'] == owner['control_group']
                and row['boot_id'] == workers[0]['boot_id'], 'Same owned actor epoch and boot')
        actual = live_worker(row['pid'])
        require({k: actual[k] for k in WORKER_KEYS} == {k: row[k] for k in WORKER_KEYS},
                'Native worker identity changed')
    return tuple(tuple(row[k] for k in WORKER_KEYS) for row in workers)


def request_rank_join(requests, rank_receipts, owner, workers, manifest_sha):
    """Join content-verified producer records AFTER native TP2 witnesses exist.

    Parent must hash-bind every input and independently validate actual tensors,
    density math and producer source. This join never substitutes for those.
    """
    require(type(manifest_sha) is str and len(manifest_sha) == 64
            and all(c in '0123456789abcdef' for c in manifest_sha), 'Exact manifest digest')
    require(len(requests) == 6 and len(rank_receipts) == 12, 'Original six requests on both ranks')
    require(len({r['native_request_id'] for r in requests}) == 6, 'Unique original request IDs')
    by_key = {(r['attempt_index'], r['tp_rank']): r for r in rank_receipts}
    require(len(by_key) == 12, 'No repeated rank receipt')
    for index, request in enumerate(requests):
        require(request['attempt_index'] == index and request['seed'] == 2026092900 + index
                and request['max_tokens'] == 2048, 'Original K6 order/seed/cap')
        for rank, worker in enumerate(workers):
            row = by_key[(index, rank)]
            require(row['native_request_id'] == request['native_request_id']
                    and row['body_sha256'] == request['body_sha256']
                    and row['prompt_ids_sha256'] == request['prompt_ids_sha256'], 'Exact native request join')
            require(row['actor_manifest_sha256'] == manifest_sha
                    and row['invocation_id'] == owner['invocation_id']
                    and row['worker_identity'] == {k: worker[k] for k in WORKER_KEYS},
                    'Each receipt binds exact native worker and actor')
            require(row['resident_before_sha256'] == row['resident_after_sha256'],
                    'Resident policy changed during original request')
    return {'requests': 6, 'rank_joins': 12, 'native_density_qualified': False,
            'optimizer_admission': False, 'full_cycle_qualified': False}


if __name__ == '__main__':
    print(json.dumps({'status': 'DEFAULT_OFF_SOURCE_BOUNDARY', 'dispatch_ready': False,
                      'missing': ['actual TP2 resident producer', 'actual TP2 density producer',
                                  'complete original TRAIN K6 group', 'native W4 gradient qualification'],
                      'framework_imports': 0, 'GPU_calls': 0}))
