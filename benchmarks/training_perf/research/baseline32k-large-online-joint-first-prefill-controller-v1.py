"""Default-off copy-bridge/OFD parent for one allocation-only native B2 prefill."""
import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE/'baseline32k-unsloth-large-copy-profile-controller-v14.py'
ORIGINAL_SHA = 'de0bdd0adb5a951673754a4852f77827f728edd1daab51ec7233aaf5379848df'
LABEL = 'baseline32k-large-online-joint-first-prefill-v1'
AP_NAME = 'baseline32k-large-online-joint-first-prefill-admitted-v1.json'
CAPS = {'0':31300,'1':31300,'2':22500,'3':22500,'4':22500,'5':31300}


def transform(source):
    assert hashlib.sha256(source.encode()).hexdigest() == ORIGINAL_SHA
    pairs = [
        ('baseline32k-unsloth-large-copy-profile-admitted-v14.json', AP_NAME),
        ("OWNER = 'baseline32k-unsloth-large-copy-profile-v14'", "OWNER = '"+LABEL+"'"),
        ("NAME = 'gemma-swe-unsloth-large-copy-profile-v14'", "NAME = 'gemma-swe-"+LABEL+"'"),
        ("queued['gpus'] == [0, 1, 5] and queued['timeout_seconds'] == 1000", "queued['gpus'] == list(range(6)) and queued['timeout_seconds'] == 220"),
        ("queued['kind'] == 'diagnostic' and queued['cpu_threads'] == 4", "queued['kind'] == 'diagnostic' and queued['cpu_threads'] == 4 and queued['max_ram_gib'] == 64\n    assert queued['max_gpu_memory_mib'] == plan['first_prefill_caps_mib'] == CAPS"),
        ('BASELINE32K_UNSLOTH_LARGE_SHARDED_V11_ROOT_ALLOWED', 'BASELINE32K_UNSLOTH_LARGE_SHARDED_V9_ROOT_ALLOWED'),
        ("'--kill-after=20s',\n            '900s'", "'--kill-after=5s',\n            '180s'"),
        ('deadline = began + 980', 'deadline = began + 200'),
        ("and len(plan['GPU_UUIDs']) == 3", "and len(plan['GPU_UUIDs']) == 6"),
        ("deadline-45, 'Reference deadline'", "deadline-10, 'First-prefill parent200s SOFT deadline'"),
        ("result.get('actual_global_step') == 2\n                             and result.get('verified_genuine_GRPO_updates', 0) >= 1",
         "result.get('actual_global_step') == 0\n                             and result.get('verified_genuine_GRPO_updates') == 0\n                             and result.get('trained') is False\n                             and result.get('actual_optimizer_calls') == 0\n                             and result.get('actual_completed_generation_calls') == 0\n                             and result.get('actual_completed_reward_groups') == 0\n                             and result.get('actual_completed_learner_calls') == 0\n                             and result.get('joint_first_prefill',{}).get('native_entire_model_prefill_returned') is True\n                             and result.get('joint_first_prefill',{}).get('explicit_stop_issued') is True\n                             and result.get('joint_first_prefill',{}).get('prefill_method_restored') is True\n                             and result.get('joint_first_prefill',{}).get('attention_bindings_restored') is True\n                             and result.get('joint_first_prefill',{}).get('local_returned_calls') == 50\n                             and result.get('joint_first_prefill',{}).get('global_returned_calls') == 10"),
        ("['docker', 'stop', '-t', '20', cid], capture_output=True, timeout=25", "['docker', 'stop', '-t', '5', cid], capture_output=True, timeout=10"),
        ("['docker', 'rm', cid], capture_output=True, timeout=10", "['docker', 'rm', cid], capture_output=True, timeout=5"),
        ('record.update(seconds=time.monotonic()-began, finished_UTC=', 'record.update(closed=True,seconds=time.monotonic()-began, finished_UTC='),
    ]
    marker = "        record['queue_ingress'] = queue_ingress(output, plan)"
    block = """
        assert plan['joint_first_prefill_probe'] is True and plan['first_prefill_caps_mib']==CAPS
        assert (plan['consumer_seconds'],plan['parent_seconds'],plan['queue_seconds'])==(180,200,220)
        assert plan['parent_deadline_scope']=='200s soft parent;220s hard outer queue;180s consumer+5s kill'
        assert plan['GPU_UUIDs']==plan['reserved_GPU_UUIDs'] and plan['physical_GPU_indices']==list(range(6))
        import xml.etree.ElementTree as XML
        hardware=XML.fromstring(call(['nvidia-smi','--id='+','.join(plan['GPU_UUIDs']),'-q','-x'])).findall('gpu')
        assert [g.findtext('uuid') for g in hardware]==plan['GPU_UUIDs']
        assert all(p.findtext('type')=='G' for g in hardware for p in g.findall('processes/process_info')), 'Existing compute owner'
        assert json.loads((ROOT/'grpo_workstation_lab/orchestration/state.json').read_text())['active_lab_jobs']==[]
        free=[int(float(g.findtext('fb_memory_usage/free').split()[0])) for g in hardware]
        assert all(value-CAPS[str(i)]>=512 for i,value in enumerate(free)), 'Fresh NVML free-margin gate, not a CUDA physical-capacity claim'
        record['fresh_allocation_headroom']=dict(free_mib=free,added_caps_mib=CAPS,reserve_mib=512)
        record['qualification_scope']='First entire model prefill capacity only; no completed generation, reward, learner, update, speed, MFU or quality'
"""
    pairs.append((marker, marker+block))
    changed = source
    changes = []
    for before, after in pairs:
        count = changed.count(before)
        assert count >= 1, before[:120]
        changed = changed.replace(before, after)
        changes.append(dict(before=before, after=after, count=count))
    inverse = changed
    for item in reversed(changes):
        assert inverse.count(item['after']) == item['count'], item['after'][:120]
        inverse = inverse.replace(item['after'], item['before'])
    assert inverse == source
    compile(changed, '<copy-only joint first-prefill parent>', 'exec', dont_inherit=True)
    return changed, changes


def namespace():
    source, _ = transform(ORIGINAL.read_text())
    private = dict(__name__='_private_joint_first_prefill_parent', __file__=str(Path(__file__).resolve()), CAPS=CAPS)
    exec(compile(source, str(Path(__file__).resolve())+':private-parent', 'exec', dont_inherit=True), private)
    return private


def run(output):
    return namespace()['run'](output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.run:
        assert args.output is not None
        raise SystemExit(run(args.output))
    print('{"default_off":true,"framework_GPU_Docker_calls":0}')
