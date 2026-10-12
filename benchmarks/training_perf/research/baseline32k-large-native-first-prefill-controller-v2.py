"""Default-off150s native first-prefill allocation probe; no worker/math edits."""
import argparse, hashlib, json, pathlib, sys, types
H=pathlib.Path(__file__).resolve().parent
F=H/'rl32k_baseline_audit_20261012'
SUPPORT_SHA='be09131d691d6bfcc6eb45dda0f585c41bee0543ff1da6a1000ecaadb88a2728'
LABEL='rl32k-longbench-large-first-prefill-v2'
CAPS={'0':31300,'1':31300,'2':22500,'3':22500,'4':22500,'5':31300}
PAIRS=[("queued['timeout_seconds'] == 2500","queued['timeout_seconds'] == 180"),
 ('deadline = began + 2480','deadline = began + 170'),
 ("'2400s', '/env/venv/bin/python'","'150s', '/env/venv/bin/python'"),
 ("'--kill-after=20s'","'--kill-after=5s'"),
 ("deadline-45, 'Reference deadline'","deadline-10, 'Reference deadline'"),
 ("['docker', 'stop', '-t', '20', cid], capture_output=True, timeout=25","['docker', 'stop', '-t', '5', cid], capture_output=True, timeout=10"),
 ("['docker', 'rm', cid], capture_output=True, timeout=10","['docker', 'rm', cid], capture_output=True, timeout=5")]
MARKER="        record['queue_ingress'] = queue_ingress(output, plan)\n"
BLOCK="""        assert plan['first_prefill_probe'] is True and plan['parent_seconds'] == 170
        assert plan['first_prefill_caps_mib'] == {'0':31300,'1':31300,'2':22500,'3':22500,'4':22500,'5':31300}
        caps = plan['first_prefill_caps_mib']
        free_rows = call(['nvidia-smi', '--id='+','.join(plan['reserved_GPU_UUIDs']),
            '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], seconds=5)
        free = {row.split(',')[0].strip():int(row.split(',')[1].strip()) for row in free_rows.splitlines()}
        assert set(free) == set(plan['reserved_GPU_UUIDs'])
        headroom = {str(i):dict(UUID=u, fresh_NVML_free_mib=free[u],
            added_queue_cap_mib=caps[str(i)], board_headroom_mib=free[u]-caps[str(i)])
            for i,u in enumerate(plan['reserved_GPU_UUIDs'])}
        assert all(row['board_headroom_mib'] >= 512 for row in headroom.values())
        record['allocation_headroom'] = dict(captured_UTC=datetime.now(timezone.utc).isoformat(), devices=headroom,
            scope='Fresh board-free minus added-memory cap. Not CUDA allocator fragmentation or kernel allocated/reserved evidence.')
        record['first_prefill_scope'] = '150s consumer including native load/prefill; allocation cohort changed, not a comparable speed benchmark. Genuine baseline/quality remain unknown.'
"""
QUEUE_MARKER="    assert queued['kind'] == 'performance' and queued['cpu_threads'] == 4\n"
QUEUE_BLOCK="    assert queued['max_gpu_memory_mib'] == plan['first_prefill_caps_mib']\n"

def support():
    path=F/'keeper_controller_support_v2.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SUPPORT_SHA
    if str(F) not in sys.path:sys.path.insert(0,str(F))
    import keeper_controller_support_v2 as module
    return module

def transform(source):
    changed=source
    for before,after in PAIRS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    assert changed.count(MARKER)==1 and changed.count(QUEUE_MARKER)==1
    changed=changed.replace(MARKER,MARKER+BLOCK,1).replace(QUEUE_MARKER,QUEUE_MARKER+QUEUE_BLOCK,1)
    inverse=changed.replace(MARKER+BLOCK,MARKER,1).replace(QUEUE_MARKER+QUEUE_BLOCK,QUEUE_MARKER,1)
    for before,after in reversed(PAIRS):inverse=inverse.replace(after,before,1)
    assert inverse==source
    compile(changed,'<private bounded full resolved controller>','exec',dont_inherit=True)
    return changed

def render(size,admission):
    assert size=='large'
    source,control=support().render(size,admission)
    return transform(source),control

def execute_code(original_text):
    before="plan['consumer_seconds']==(1800 if size=='native-small' else 2400)"
    after="plan['consumer_seconds']==(1800 if size=='native-small' else 150)"
    qbefore="plan['queue_seconds']==(1900 if size=='native-small' else 2500)"
    qafter="plan['queue_seconds']==(1900 if size=='native-small' else 180)"
    assert original_text.count(before)==original_text.count(qbefore)==1
    changed=original_text.replace(before,after,1).replace(qbefore,qafter,1)
    assert changed.replace(after,before,1).replace(qafter,qbefore,1)==original_text
    module=compile(changed,'<private full keeper support>','exec',dont_inherit=True)
    return next(c for c in module.co_consts if isinstance(c,types.CodeType) and c.co_name=='execute')

def run(output,admission):
    module=support();text=(F/'keeper_controller_support_v2.py').read_text()
    assert not module.execute.__code__.co_freevars
    plan=json.loads(pathlib.Path(admission).read_text())
    assert plan['measurement_mode']=='pilot' and plan['queue_label']==LABEL
    assert plan['consumer_seconds']==150 and plan['parent_seconds']==170 and plan['queue_seconds']==180
    assert plan['first_prefill_probe'] is True and plan['first_prefill_caps_mib']==CAPS
    def label(size,mode):
        assert size=='large' and mode=='pilot'
        return LABEL
    globals_=dict(module.execute.__globals__,label=label,render=render)
    private=types.FunctionType(execute_code(text),globals_,module.execute.__name__,module.execute.__defaults__,module.execute.__closure__)
    return private('large',output,admission)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    parser.add_argument('--output',type=pathlib.Path);parser.add_argument('--admission',type=pathlib.Path);args=parser.parse_args()
    if not args.run:print('{"default_off":true,"GPU_Docker_calls":0}')
    else:
        assert args.output is not None and args.admission is not None
        raise SystemExit(run(args.output,args.admission))
