"""Bounded source preparation only; no framework/model/queue access."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = 'sft31-32k-context-resume-20261011-grouped-native-operation-'
NEW = 'grpo-fullcycle-large-default-20261011-'


def worker_source():
    source = (HERE / (OLD + 'worker-v1.py')).read_text()
    edits = [
        ('PREFIX = ' + repr(OLD), 'PREFIX = ' + repr(NEW)),
        ("PREFIX + 'PREP-v1.json'", "PREFIX + 'native-operation-PREP-v2.json'"),
        ("PREFIX + 'admitted-v1.json'", "PREFIX + 'native-operation-admitted-v2.json'"),
        ('        from torch.utils.checkpoint import checkpoint\n', ''),
        ('from torch.distributed.fsdp import register_fsdp_forward_method',
         'from torch.distributed.fsdp import register_fsdp_forward_method, fully_shard'),
        ("        candidate = load(HERE / 'sft31-32k-context-resume-20261011-attention-candidate-v1.py', 'attention32k')",
         "        candidate = load(HERE / 'sft31-32k-context-resume-20261011-attention-candidate-v1.py', 'attention32k')\n        scheduler = load(HERE / (PREFIX + 'fullmodel-v1.py'), 'grpo_native_group_autograd')\n        operation = load(HERE / (PREFIX + 'native-operation-v1.py'), 'grpo_native_group_operation')\n        replicated_init = scheduler.ignored_init(original.init_policy, fully_shard, enabled=True)"),
        ('lambda: original.init_policy(policy, base)', 'lambda: replicated_init(policy, base)'),
        ('lambda: fixture.run(torch, checkpoint, policy,', 'lambda: operation.run(torch, scheduler, policy,'),
        ("policy_source='original_factory25_and_initializer_v1'", "policy_source='original_factory25_initializer_v1_public_ignored_LoRA_seam'"),
        ('            original_canonical_bytes=2745630720, four_raw_slot_bytes=1139539968,',
         '            original_canonical_bytes=2745630720, four_raw_slot_bytes=1139539968,\n            all14_LoRA_gradients=True, hidden_input_gradient=True, complete_group_autograd=True,\n            fullpolicy_qualified=False, actor_policy_equivalence_qualified=False,'),
    ]
    for before, after in edits:
        assert source.count(before) == 1, before
        source = source.replace(before, after, 1)
    start = source.index('def root_fixture(')
    stop = source.index('@contextmanager\ndef attention_binding', start)
    source = source[:start] + source[stop:]
    start = source.index('        fixture_path = ')
    stop = source.index('        generator = ', start)
    source = source[:start] + source[stop:]
    ast.parse(source)
    return source


def controller_source():
    source = (HERE / (OLD + 'controller-v1.py')).read_text()
    source = source.replace('PREFIX = ' + repr(OLD), 'PREFIX = ' + repr(NEW))
    source = source.replace("PREFIX + 'worker-v1.py'", "PREFIX + 'native-operation-worker-v2.py'")
    ast.parse(source)
    return source


def main():
    worker = HERE / (NEW + 'native-operation-worker-v2.py')
    controller = HERE / (NEW + 'native-operation-controller-v2.py')
    worker.write_text(worker_source())
    controller.write_text(controller_source())
    prep = json.loads((HERE / (OLD + 'PREP-v1.json')).read_text())
    prep.update(schema='grpo_native_complete_group_operation_PREP_v2',
                job_label='grpo31-native-complete-group56-59-32k-held-v2')
    pins = prep['source_sha256']
    for filename in ('worker-v1.py', 'controller-v1.py'):
        del pins[str(HERE / (OLD + filename))]
    del pins[str(HERE / 'sft31-32k-context-resume-20261011-grouped-owner-fixture-v1.py')]
    for path in (worker, controller, HERE / (NEW + 'native-operation-v1.py'),
                 HERE / (NEW + 'fullmodel-v1.py')):
        pins[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Exact current source identities; no historical source-equality claim.
    for filename in pins:
        path = Path(filename)
        assert path.stat().st_size <= 2**20
        pins[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    prep['dispatch_hold_reasons'] = [
        'Actual native CUDA/FSDP/autograd and allocator lifetime unqualified',
        'Installed-source closure and resource envelope require root review',
        'No admission, queue mutation or GPU execution in this preparation',
        'Factory25 actor native-policy arithmetic equality remains unqualified',
    ]
    plan_path = HERE / (NEW + 'native-operation-PREP-v2.json')
    plan_path.write_text(json.dumps(prep, indent=2) + '\n')
    queue = json.loads((HERE / (OLD + 'queue-PREP-v1.json')).read_text())
    queue['label'] = prep['job_label']
    queue['command'][1] = str(controller)
    queue['decision'] = ('Does six-rank actual32768 complete-group original native FW/input-VJP/'
                         'all14 replicated LoRA gradients fit22GiB per rank? No fullpolicy qualification.')
    queue['source_sha256'] = {**pins, str(plan_path): hashlib.sha256(plan_path.read_bytes()).hexdigest()}
    (HERE / (NEW + 'native-operation-queue-PREP-v2.json')).write_text(json.dumps(queue, indent=2) + '\n')


if __name__ == '__main__':
    main()
