"""Default-off copied-runtime parent; native B1 loss/backward is the sole gate."""
import argparse
import hashlib
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
ORIGINAL=HERE/'baseline32k-large-joint-first-prefill-controller-v1.py'
ORIGINAL_SHA='db3589ab89a7fb955549e157cca2e39b1fd6c40005d42df55bc8883a68f48d85'
LABEL='baseline32k-large-B1-tail-trim-learner-v1'
AP_NAME='baseline32k-large-B1-tail-trim-learner-admitted-v1.json'
CAPS={'0':31400,'1':31400,'2':23500,'3':23500,'4':23500,'5':31400}


def source_control():
    raw=ORIGINAL.read_bytes();assert hashlib.sha256(raw).hexdigest()==ORIGINAL_SHA
    spec=importlib.util.spec_from_file_location('_copy_only_all6_parent_v1',ORIGINAL)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.transform(module.ORIGINAL.read_text())[0]


def transform(source):
    assert source==source_control()
    start=source.index("passed=process.returncode == 0 and result['passed'] and result['closed']")
    end=source.index('                             and footprint(durable)',start)
    accepted=source[start:end]
    replacement="""passed=process.returncode == 0 and result['passed'] and result['closed']
                             and result.get('schema')=='baseline32k_large_B1_tail_trim_learner_actual_v1'
                             and result.get('diagnostic_no_actor') is True
                             and result.get('diagnostic_no_optimizer') is True
                             and result.get('actual_optimizer_calls')==0
                             and not result.get('steps') and not result.get('generation')
                             and result.get('native_loss_finite') is True
                             and result.get('nonzero_actual_gradient') is True
                             and result.get('learner_memory_trace',{}).get('closed') is True
                             and result.get('native_completion_tail_trim',{}).get('removed_inactive_PAD0')==9
                             and result.get('native_completion_tail_trim',{}).get('original_num_items_in_batch')==1221
                             and result.get('native_completion_tail_trim',{}).get('original_prompt_advantage_scalar_objects_preserved') is True
                             and result.get('native_completion_tail_trim',{}).get('completion_views_share_original_storage') is True
"""
    pairs=[
        ('baseline32k-large-joint-first-prefill-admitted-v1.json',AP_NAME),
        ("OWNER = 'baseline32k-large-joint-first-prefill-v1'","OWNER = '"+LABEL+"'"),
        ("NAME = 'gemma-swe-baseline32k-large-joint-first-prefill-v1'","NAME = 'gemma-swe-"+LABEL+"'"),
        ("queued['timeout_seconds'] == 180","queued['timeout_seconds'] == 700"),
        ("'150s', '/env/venv/bin/python'","'600s', '/env/venv/bin/python'"),
        ('deadline = began + 170','deadline = began + 680'),
        ('first_prefill_caps_mib','learner_caps_mib'),
        ("plan['joint_first_prefill_probe'] is True","plan['tail_trim_learner_probe'] is True"),
        ("==(150,170,180)","==(600,680,700)"),
        ('170s soft parent;180s hard outer queue;150s consumer+5s kill','680s soft parent;700s hard outer queue;600s consumer+5s kill'),
        ('First-prefill parent170s SOFT deadline','B1 learner parent680s SOFT deadline'),
        ('First entire model prefill capacity only; no completed generation, reward, learner, update, speed, MFU or quality',
         'Single reconstructed nativeB1 loss/backward only; no actor, optimizer, genuine update, whole GRPO, speed, MFU or quality'),
        (accepted,replacement),
    ]
    changed=source;changes=[]
    for before,after in pairs:
        count=changed.count(before);assert count>=1,before[:120]
        changed=changed.replace(before,after);changes.append(dict(before=before,after=after,count=count))
    inverse=changed
    for item in reversed(changes):
        assert inverse.count(item['after'])==item['count']
        inverse=inverse.replace(item['after'],item['before'])
    assert inverse==source
    compile(changed,'<copy-only nativeB1 learner tail-trim parent>','exec',dont_inherit=True)
    return changed,changes


def namespace():
    changed,_=transform(source_control())
    scope=dict(__name__='_private_B1_tail_trim_parent',__file__=str(Path(__file__).resolve()),CAPS=CAPS)
    exec(compile(changed,str(Path(__file__).resolve())+':private-parent','exec',dont_inherit=True),scope)
    return scope


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.run:
        assert args.output is not None
        raise SystemExit(namespace()['run'](args.output))
    print('{"default_off":true,"framework_GPU_Docker_calls":0}')
