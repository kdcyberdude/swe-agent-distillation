"""Bounded stdlib capture source/graph contract checks; no Torch or GPU import."""
import ast
from copy import deepcopy
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import e2b_attention_bmm_alignment_resume_20261008_capture as worker


def main():
    began = time.monotonic()
    require = worker.require
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {44},
            'CPU44 and empty CUDA required')
    checks = []

    def check(label, fn):
        fn()
        checks.append(label)

    def rejected(fn):
        try:
            fn()
        except ValueError:
            return
        raise ValueError('Expected contract rejection')

    root = worker.ROOT
    sft = (root / 'benchmarks/training_perf/sft.py').read_text()
    changed = worker.fork_sft(sft)
    check('original SFT exact inverse', lambda: require(worker.inverse_sft(changed) == sft, 'Original source inverse'))
    ast.parse(changed)
    check('original source compiles with four declared seams', lambda: compile(changed, 'capture-source', 'exec'))
    check('preoptimizer stop precedes clipping and AdamW update', lambda:
          require(changed.index('raise _CaptureComplete()') < changed.index('p.grad.mul_(')
                  < changed.index('optimizer.step()'), 'No optimizer boundary'))
    check('original local loss denominator retained', lambda:
          require('loss = -logprobs.sum() * 6 / data["global_target_tokens"]' in changed,
                  'Original rank-local factor'))
    check('one actual rank1 example from first immutable batch', lambda:
          require('data["batches"][0]' in changed and '_original_global_batch["examples"][1]' in changed,
                  'Actual rank1 fixture route'))
    check('SFT source mutations fail closed', lambda: rejected(lambda: worker.fork_sft(sft.replace('torch.set_num_threads(4)', 'torch.set_num_threads(3)'))))
    for name in ('e2b_compact_sft_resume_20261008.py', 'e2b_pointer_product_sft_resume_20261008.py'):
        source = (worker.HERE / name).read_text()
        fork = worker.fork_world_guard(source)
        check(name + ' only world admission guard changes', lambda source=source, fork=fork:
              require(fork.replace("os.environ.get('WORLD_SIZE') != '1'", "os.environ.get('WORLD_SIZE') != '6'", 1) == source,
                      'Wrapper arithmetic unchanged'))
        ast.parse(fork)
    check('world guard mutation rejected', lambda: rejected(lambda: worker.fork_world_guard('pass')))

    class Node:
        def __init__(self, name, *children):
            self.label = name
            self.next_functions = [(child, 0) for child in children]

        def name(self):
            return self.label

    boundary = Node('OriginalQKVProducer')
    qk = Node('BmmBackward0', boundary)
    av = Node('BmmBackward0', Node('RecomputeSoftmaxBackward', qk), boundary)
    root_node = Node('CloneBackward0', Node('TransposeBackward0', av))
    check('attention-local graph proves AV and QK node order', lambda:
          require(worker.graph_bmms(root_node, {boundary}) == {'AV': av, 'QK': qk}, 'Exact graph routes'))
    hidden_bmm = Node('BmmBackward0')
    boundary.next_functions = [(hidden_bmm, 0)]
    check('graph stops at current Q/K/V producers', lambda:
          require(worker.graph_bmms(root_node, {boundary}) == {'AV': av, 'QK': qk}, 'Earlier layers excluded'))
    check('missing QK node rejected', lambda: rejected(lambda: worker.graph_bmms(av, {boundary, qk})))
    check('ambiguous same-depth nodes rejected', lambda: rejected(lambda:
          worker.graph_bmms(Node('Root', Node('BmmBackward0'), Node('BmmBackward0')), set())))
    check('third attention-local BMM rejected', lambda: rejected(lambda:
          worker.graph_bmms(Node('Root', av, Node('BmmBackward0')), {boundary})))

    prep = dict(default_off=True, dispatch_allowed=False, hold_reason='root admission',
                source_sha256={'fixture': 'digest'}, decision='capture only')
    plan = {**prep, 'default_off': False, 'dispatch_allowed': True, 'hold_reason': None,
            'source_sha256': {'fixture': 'digest', 'review': 'reviewhash'},
            'root_source_admission': {'path': 'review', 'sha256': 'reviewhash'}}
    check('exact prospective root admission accepted', lambda: worker.plan_contract(prep, plan))
    bad = deepcopy(plan)
    bad['decision'] = 'promote'
    check('protected capture scope mutation rejected', lambda: rejected(lambda: worker.plan_contract(prep, bad)))
    bad = deepcopy(plan)
    bad['source_sha256']['fixture'] = 'different'
    check('prepared source pin mutation rejected', lambda: rejected(lambda: worker.plan_contract(prep, bad)))
    bad = deepcopy(plan)
    bad['dispatch_allowed'] = False
    check('default-off capture remains blocked', lambda: rejected(lambda: worker.plan_contract(prep, bad)))
    bad = deepcopy(plan)
    del bad['source_sha256']['review']
    check('unpinned root review rejected', lambda: rejected(lambda: worker.plan_contract(prep, bad)))

    default = subprocess.run([sys.executable, str(Path(worker.__file__).resolve())],
                             capture_output=True, text=True, timeout=5, check=True)
    check('default CLI performs no framework GPU HTTP calls', lambda:
          require(json.loads(default.stdout) == {'dispatch_allowed': False, 'framework_GPU_HTTP_calls': 0},
                  'Default CLI must remain inert'))
    check('no framework imported into CPU proof', lambda:
          require(not any(name in sys.modules for name in ('torch', 'numpy', 'transformers', 'triton')), 'CPU-only source proof'))
    hwm = int(next(row.split()[1] for row in Path('/proc/self/status').read_text().splitlines()
                   if row.startswith('VmHWM:'))) * 1024
    require(hwm <= 300 * 2**20 and time.monotonic() - began <= 120, 'Actual bounded CPU proof')
    result = dict(schema='e2b_attention_bmm_alignment_capture_CPU_proof_v1', passed=True, checks=checks,
                  checks_passed=len(checks), GPU_HTTP_framework_calls=0, actual_trace_operand_payloads_read=False,
                  numerical_or_training_qualification=False, CPU_affinity=sorted(os.sched_getaffinity(0)),
                  peak_RSS_bytes=hwm, inherited_ru_maxrss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  wall_seconds=time.monotonic() - began, source_fork_sha256=worker.hashlib.sha256(changed.encode()).hexdigest())
    path = worker.HERE / 'e2b-attention-bmm-alignment-resume-20261008-capture-CPU-proof-v1.json'
    worker.write(path, result)
    print(json.dumps({key: result[key] for key in ('passed', 'checks_passed', 'peak_RSS_bytes', 'wall_seconds')}))


if __name__ == '__main__':
    main()
