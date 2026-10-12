"""CPU AST command/configuration proof only; never invokes Docker or GPU."""
import ast, hashlib, json, pathlib, resource, textwrap, time, types
H=pathlib.Path(__file__).parent
OLD=H/'baseline32k-D512-GQA-decode-controller-v1.py'
NEW=H/'baseline32k-D512-GQA-decode-controller-exec-tmpfs-v2.py'
OUT=H/'baseline32k-D512-GQA-decode-controller-exec-tmpfs-CPUproof-v2.json'
MARKER="        assert actual['HostConfig']['DeviceRequests'][0]['DeviceIDs'] == [uuid]\n"
BLOCK="""        tmpfs = actual['HostConfig']['Tmpfs']['/tmp']
        options = set(tmpfs.split(','))
        assert {'exec', 'nosuid', 'nodev'} <= options and 'noexec' not in options
        record['private_tmpfs'] = dict(requested='/tmp:size=134217728,exec,nosuid,nodev',
            actual_HostConfig_Tmpfs=actual['HostConfig']['Tmpfs'], actual_Mounts=actual.get('Mounts'),
            guest_proc_mount_flags=None,
            scope='Explicit private executable tmpfs configuration; guest mount flags and actual DSO loading remain outcome gates.')
"""

def run():
    began=time.monotonic();old=OLD.read_text();new=NEW.read_text();checks=[]
    assert new.replace(MARKER+BLOCK,MARKER,1).replace("'--tmpfs', '/tmp:size=134217728,exec,nosuid,nodev'","'--tmpfs', '/tmp:size=134217728,nosuid,nodev'",1)==old
    checks.append('exact_entire_source_inverse_tmpfs_option_and_inspect_witness_only')
    tree=ast.parse(new);run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    command=next(n for n in ast.walk(run) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='command' for t in n.targets))
    env={'owner':'CPU_OWNED_ONLY','uuid':'GPU-CPU-FACADE','runtime':types.SimpleNamespace(SNAPSHOT=pathlib.Path('/readonly/source_snapshot')),
      'durable':pathlib.Path('/NEW/private_owned'), 'WORKER':H/'baseline32k-D512-GQA-decode-candidate-v1.py',
      'IMAGE':'sha256:CPU_FACADE','admission':{'expected_sm':'8.9'},'os':types.SimpleNamespace(
         sched_getaffinity=lambda _: {44,45},getgid=lambda:1000)}
    args=eval(compile(ast.Expression(command.value),'<actual docker command AST>','eval'),env)
    assert args[args.index('--tmpfs')+1]=='/tmp:size=134217728,exec,nosuid,nodev'
    assert args[args.index('--memory')+1]=='8g' and args[args.index('--memory-swap')+1]=='8g'
    assert args[args.index('--cpuset-cpus')+1]=='44,45' and args[args.index('--cpus')+1]=='2'
    assert args[args.index('--network')+1]=='none' and '--read-only' in args and '--cap-drop' in args
    assert '--output' in args and args[args.index('--output')+1]=='/output/probe'
    assert '120s' in args and '/input/probe.py' in args
    assert 'TRITON_CACHE_DIR=/tmp/triton' in args and 'TMPDIR=/tmp' in args
    assert not any(a.startswith('HOME=') for a in args)
    checks.append('actual_command_AST_private_exec128MiB_no_new_caps_network_worker_or_bounds')
    code=compile(textwrap.dedent(BLOCK),'<actual inspect witness block>','exec')
    successes=[];failures=[]
    for flags in ('size=134217728,exec,nosuid,nodev','rw,exec,nosuid,nodev,size=134217728'):
        actual={'HostConfig':{'Tmpfs':{'/tmp':flags}},'Mounts':[{'Type':'tmpfs','Destination':'/tmp'}]};record={}
        exec(code,{'actual':actual,'record':record});assert record['private_tmpfs']['actual_HostConfig_Tmpfs'] is actual['HostConfig']['Tmpfs']
        assert record['private_tmpfs']['actual_Mounts'] is actual['Mounts'] and record['private_tmpfs']['guest_proc_mount_flags'] is None
        successes.append(flags)
    for flags in ('size=134217728,nosuid,nodev','size=134217728,noexec,nosuid,nodev',
      'size=134217728,exec,noexec,nosuid,nodev','size=134217728,exec,nodev','size=134217728,exec,nosuid'):
        try:exec(code,{'actual':{'HostConfig':{'Tmpfs':{'/tmp':flags}},'Mounts':[]},'record':{}})
        except AssertionError:failures.append(flags)
        else:raise AssertionError('invalid private mount configuration accepted')
    checks.append('two_positive_five_negative_exact_actual_inspect_flag_gates_unknown_guest_flags')
    return {'status':'PASS_CPU_SOURCE_AND_CONFIGURATION_FACADE_ONLY','passed':True,'checks':checks,
      'parent_sha256':hashlib.sha256(NEW.read_bytes()).hexdigest(),'predecessor_sha256':hashlib.sha256(OLD.read_bytes()).hexdigest(),
      'positive_tmpfs_metadata':successes,'negative_tmpfs_metadata':failures,'worker_unchanged':'393acc7e40aaeb7face1a656ec72cf0fbb154243b3eaf5fcba4ce98122fc4430',
      'retained_pre_freeze_CPU_failure':{'stage':'CPU command facade HOME guard','error':'AssertionError from substring HOME= matching XDG_CACHE_HOME=',
        'correction':'Check actual argument.startswith(HOME=); no parent/Docker/worker/environment behavior changed.'},
      'wall_s':time.monotonic()-began,'peak_RSS_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
      'qualification':{'source_inverse':True,'CPU_exact_command_and_inspect_predicates':True,'actual_guest_mount_flags':False,'actual_DSO_loader':False,'Triton_compile':False,'numerical_or_performance':False}}

if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
    result=run();OUT.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps({'passed':True,'checks':len(result['checks'])}))
