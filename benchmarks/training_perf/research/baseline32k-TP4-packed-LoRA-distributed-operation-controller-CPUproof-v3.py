"""CPU-only host16 resource routing check; no Docker/framework execution."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
OLD = HERE/'baseline32k-TP4-packed-LoRA-distributed-operation-controller-v2.py'
NEW = HERE/'baseline32k-TP4-packed-LoRA-distributed-operation-controller-v3.py'


def run():
    start = time.monotonic()
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    text = NEW.read_text()
    inverses = [
        ('baseline32k-TP4-packed-LoRA-distributed-operation-v3', 'baseline32k-TP4-packed-LoRA-distributed-operation-v2'),
        ("queued['max_ram_gib'] == 16", "queued['max_ram_gib'] == 8"),
        ("'--memory', '16g', '--memory-swap', '16g'", "'--memory', '8g', '--memory-swap', '8g'"),
        ("host['MemorySwap'] == 16*2**30", "host['MemorySwap'] == 8*2**30"),
        ('baseline32k_TP4_packed_LoRA_distributed_operation_controller_v3', 'baseline32k_TP4_packed_LoRA_distributed_operation_controller_v2'),
    ]
    for before, after in inverses:
        assert text.count(before) == 1
        text = text.replace(before, after)
    assert text == OLD.read_text()
    checks = ['Exact complete inverse: five resource/identity substitutions only']
    spec = importlib.util.spec_from_file_location('host16_cpu_resource_control', NEW)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    runtime = SimpleNamespace(SNAPSHOT=Path('/readonly-runtime'))
    durable, plan = Path('/new-output'), Path('/new-output/packed-plan.json')
    cores = [8, 9, 10, 11]
    command = mod.consumer_command(runtime, durable, plan, '1'*64, cores)
    assert command[command.index('--memory')+1] == '16g'
    assert command[command.index('--memory-swap')+1] == '16g'
    assert command[command.index('--cpus')+1] == '4'
    assert '--kill-after=5s' in command and '120s' in command
    assert command[command.index('--tmpfs')+1] == '/tmp:size=134217728,exec,nosuid,nodev'
    checks.append('Actual command16g/swap16g, original120s, executable tmpfs, CPU4 and four UUIDs')
    mounts = []
    for i, item in enumerate(command):
        if item == '--mount':
            fields = dict(value.split('=', 1) for value in command[i+1].split(',') if '=' in value)
            mounts.append(dict(Source=fields['source'], Destination=fields['target'], RW='readonly' not in command[i+1].split(',')))
    env = [command[i+1] for i, item in enumerate(command) if item == '-e']
    actual = dict(Id='owned', Image=mod.IMAGE, Config=dict(Labels={'gemma-swe.unsloth-owner':mod.LABEL}, Env=env),
        HostConfig=dict(ReadonlyRootfs=True, Memory=16*2**30, MemorySwap=16*2**30, NetworkMode='none',
            NanoCpus=4*10**9, PidsLimit=256, CpusetCpus='8,9,10,11',
            DeviceRequests=[dict(DeviceIDs=mod.UUIDS)], Tmpfs={'/tmp':'size=134217728,exec,nosuid,nodev'}), Mounts=mounts)
    mod.inspect_consumer(actual, 'owned', runtime, durable, plan, cores)
    checks.append('Actual inspect consumer contract accepts16GiB while all sources remain readonly')
    for field, value in [('Memory', 8*2**30), ('MemorySwap', 8*2**30), ('Memory', 32*2**30)]:
        bad = copy.deepcopy(actual)
        bad['HostConfig'][field] = value
        try:
            mod.inspect_consumer(bad, 'owned', runtime, durable, plan, cores)
        except AssertionError:
            checks.append('Inspect rejects '+field+'='+str(value))
        else:
            raise AssertionError('Resource mismatch admitted')
    tree = ast.parse(NEW.read_text())
    fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'queue_and_lease_gate')
    gate = next(node for node in fn.body if isinstance(node, ast.Assert) and 'max_ram_gib' in ast.unparse(node))
    code = compile(ast.Module(body=[gate], type_ignores=[]), '<actual queue host resource assert>', 'exec')
    for ram, accepted in [(16, True), (8, False), (32, False)]:
        try:
            exec(code, {'queued':dict(timeout_seconds=180, cpu_threads=4, max_ram_gib=ram)})
        except AssertionError:
            assert not accepted
        else:
            assert accepted
        checks.append('Actual queue resource predicate hostRAM'+str(ram)+' accepted='+str(accepted))
    result = subprocess.run(['python3', '-B', str(NEW)], capture_output=True, text=True, timeout=3)
    assert result.returncode == 0 and json.loads(result.stdout) == dict(default_off=True, GPU_Docker_calls=0)
    checks.append('Actual no-argument invocation remains default-off')
    old_proof = HERE/'baseline32k-TP4-packed-LoRA-distributed-operation-controller-CPUproof-v2.json'
    original = json.loads(old_proof.read_text())
    assert original['passed_CPU_source_and_facades'] and original['controller_sha256'] == sha(OLD)
    report = dict(schema=3, passed_CPU_resource_delta=True, controller_sha256=sha(NEW), source_sha256={str(path):sha(path) for path in (OLD,NEW,Path(__file__),old_proof)},
        checks=checks, check_count=len(checks), seconds=time.monotonic()-start,
        unchanged_v2_CPU_checks_reused=27, GPU_Docker_calls=0,
        scope='Exact resource/identity-only derivative; prior five-ownFD/source/copy/cleanup/operation result guards reused. New runtime and distributed arithmetic remain unqualified.')
    target = HERE/'baseline32k-TP4-packed-LoRA-distributed-operation-controller-CPUproof-v3.json'
    assert not target.exists()
    target.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(passed=True, controller_sha256=sha(NEW), proof_sha256=sha(target), checks=len(checks))))


if __name__ == '__main__':
    run()
