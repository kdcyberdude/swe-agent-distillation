"""Default-off copied-runtime nativeB1 profiler parent; no actor or optimizer."""
import argparse
import hashlib
import importlib.util
from pathlib import Path

HERE=Path(__file__).resolve().parent
ORIGINAL=HERE/'baseline32k-large-B1-tail-trim-learner-controller-v1.py'
ORIGINAL_SHA='7257fa82884aec3800f92b3913e6705666377744705da13e26609c89e1357cd4'
LABEL='baseline32k-large-B1-tail-trim-learner-profile-v1'
AP_NAME='baseline32k-large-B1-tail-trim-learner-profile-admitted-v1.json'
CAPS={'0':31400,'1':31400,'2':23500,'3':23500,'4':23500,'5':31400}


def source_control():
    assert hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()==ORIGINAL_SHA
    spec=importlib.util.spec_from_file_location('_earned_native_B1_parent',ORIGINAL)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.transform(module.source_control())[0]


def transform(source):
    assert source==source_control()
    pairs=[('baseline32k-large-B1-tail-trim-learner-admitted-v1.json',AP_NAME),
        ("OWNER = 'baseline32k-large-B1-tail-trim-learner-v1'","OWNER = '"+LABEL+"'"),
        ("NAME = 'gemma-swe-baseline32k-large-B1-tail-trim-learner-v1'","NAME = 'gemma-swe-"+LABEL+"'"),
        ("queued['timeout_seconds'] == 700","queued['timeout_seconds'] == 480"),
        ("'600s', '/env/venv/bin/python'","'420s', '/env/venv/bin/python'"),
        ('deadline = began + 680','deadline = began + 460'),
        ('==(600,680,700)','==(420,460,480)'),
        ('680s soft parent;700s hard outer queue;600s consumer+5s kill','460s soft parent;480s hard outer queue;420s consumer+5s kill'),
        ('B1 learner parent680s SOFT deadline','B1 learner profiler parent460s SOFT deadline'),
        ("result.get('schema')=='baseline32k_large_B1_tail_trim_learner_actual_v1'","result.get('schema')=='baseline32k_large_B1_tail_trim_learner_profile_actual_v1'"),
        ("plan['tail_trim_learner_probe'] is True","plan['tail_trim_learner_probe'] is True and plan['native_learner_profile_probe'] is True"),
        ("and result.get('learner_memory_trace',{}).get('closed') is True", "and result.get('learner_memory_trace',{}).get('closed') is True\n                             and result.get('native_learner_warmup',{}).get('finite') is True\n                             and result.get('native_learner_warmup',{}).get('nonzero_actual_gradient') is True\n                             and result.get('native_learner_warmup',{}).get('trainable_gradients_cleared_to_None') is True\n                             and result.get('native_learner_profile',{}).get('passed') is True\n                             and result.get('native_learner_profile',{}).get('stop_confirmed') is True\n                             and result.get('native_learner_profile',{}).get('trace_accepted') is True"),
        ('Single reconstructed nativeB1 loss/backward only; no actor, optimizer, genuine update, whole GRPO, speed, MFU or quality',
         'Profiled single reconstructed nativeB1 loss/backward attribution only; no actor, optimizer, genuine update, whole GRPO, comparable speed, MFU or quality')]
    changed=source;changes=[]
    for a,b in pairs:
        count=changed.count(a);assert count>=1,a[:100]
        changed=changed.replace(a,b);changes.append(dict(before=a,after=b,count=count))
    inverse=changed
    for item in reversed(changes):
        assert inverse.count(item['after'])==item['count']
        inverse=inverse.replace(item['after'],item['before'])
    assert inverse==source
    compile(changed,'<bounded nativeB1 learner profile parent>','exec',dont_inherit=True)
    return changed,changes


def namespace():
    changed,_=transform(source_control())
    scope=dict(__name__='_private_B1_native_learner_profile_parent',__file__=str(Path(__file__).resolve()),CAPS=CAPS)
    exec(compile(changed,str(Path(__file__).resolve())+':private-parent','exec',dont_inherit=True),scope)
    return scope


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.run:
        assert args.output is not None
        raise SystemExit(namespace()['run'](args.output))
    print('{"default_off":true,"framework_GPU_Docker_calls":0}')
