"""Default-off CPU capability: persistent owned MainPID around the frozen probe."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import time

HERE = Path(__file__).resolve()
FROZEN = HERE.with_name('grpo31_v5_native_trace_runtime_admission_capability_resume_20261009_v2.py')
FROZEN_SHA256 = 'db0ea28662f577cb7471e9dfa605b52e9fbad42406acb491772e99010ded30a6'


def require(test, message):
    if not test:
        raise ValueError(message)


def frozen_module():
    require(hashlib.sha256(FROZEN.read_bytes()).hexdigest() == FROZEN_SHA256, 'Frozen v2 source')
    spec = importlib.util.spec_from_file_location('_grpo31_CPU_capability_frozen_v2', FROZEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepared_tree():
    frozen = frozen_module()
    tree = copy.deepcopy(frozen.TREE)
    baseline = copy.deepcopy(tree)
    changes = []
    counts = dict(supervisor_command=0,observed_parent_ops=0,original_child_command=0,
                  profiler_start_guard=0,profiler_after_stop_guard=0,failure_snapshot=0)
    run = next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name == 'run')
    for node in ast.walk(run):
        if isinstance(node,ast.Assign) and len(node.targets)==1 and ast.unparse(node.targets[0])=='command':
            require(ast.unparse(node.value)=='profile_argv(mode, output, plan)', 'Single original command seam')
            changes.append((node,'value',node.value))
            node.value=ast.parse('supervisor_argv(mode, output, plan)',mode='eval').body
            counts['supervisor_command']+=1
        if isinstance(node,ast.Assign) and len(node.targets)==1 and ast.unparse(node.targets[0])=='ops':
            require(ast.unparse(node.value)=="helpers['Ops']()", 'Single original Ops seam')
            changes.append((node,'value',node.value))
            node.value=ast.parse("ObservedOps(helpers['Ops']())",mode='eval').body
            counts['observed_parent_ops']+=1
        if isinstance(node,ast.Subscript) and ast.unparse(node)=='command[-8:]':
            changes.append((node,'value',node.value))
            node.value=ast.parse('profile_argv(mode, output, plan)',mode='eval').body
            counts['original_child_command']+=1
        if isinstance(node,ast.If) and ast.unparse(node.test)=="app is None and (output / 'app-start.json').exists()":
            changes.append((node,'body',node.body[:]))
            node.body=[ast.parse('profiler = verify_profiler(output, ops, owner, profile_argv(mode, output, plan), require_live=True)').body[0],*node.body]
            counts['profiler_start_guard']+=1
        if isinstance(node,ast.If) and ast.unparse(node.test)=="(output / 'app-after-stop.json').exists()":
            changes.append((node,'body',node.body[:]))
            node.body=[ast.parse('profiler_after_stop = verify_profiler(output, ops, owner, profile_argv(mode, output, plan), require_live=False)').body[0],*node.body]
            # Preserve the original app/MainPID survival witness and add profiler evidence.
            assignment=next(n for n in node.body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=="case['live_after_boundary']")
            changes.append((assignment.value,'keywords',assignment.value.keywords[:]))
            assignment.value.keywords += [ast.keyword(arg='profiler',value=ast.Name('profiler_after_stop',ast.Load()))]
            counts['profiler_after_stop_guard']+=1
        if isinstance(node,ast.ExceptHandler) and node.name=='error':
            changes.append((node,'body',node.body[:]))
            filename='cleanup-identity-readbacks.json' if any(isinstance(n,ast.Assign) for n in node.body) else 'failure-identity-readbacks.json'
            node.body += [ast.parse(f"retain_readbacks(output / '{filename}', ops, error)").body[0]]
            counts['failure_snapshot']+=1
    expected=dict(supervisor_command=1,observed_parent_ops=1,original_child_command=2,
                  profiler_start_guard=1,profiler_after_stop_guard=1,failure_snapshot=2)
    require(counts==expected, 'Exact persistent-parent seams: '+str(counts))
    transformed=copy.deepcopy(tree)
    for node,key,old in reversed(changes):
        setattr(node,key,old)
    require(ast.dump(tree,include_attributes=False)==ast.dump(baseline,include_attributes=False), 'Whole frozen v2 inverse')
    return ast.fix_missing_locations(transformed),dict(counts,whole_frozen_v2_AST_inverse=True,
        original_identity_KillMode_pidfd_cleanup_and_report_guards_unchanged=True)


class ObservedOps:
    """Keep bounded raw readbacks; delegate all decisions to unchanged strict helpers."""
    def __init__(self, original):
        self.original=original
        self.readbacks=[]

    def _call(self, name, *args):
        value=getattr(self.original,name)(*args)
        self.readbacks.append(dict(at_monotonic_ns=time.monotonic_ns(),method=name,args=list(args),value=value))
        self.readbacks=self.readbacks[-16:]
        return value

    def show(self, unit):
        return self._call('show',unit)

    def cmdline(self, pid):
        return self._call('cmdline',pid)

    def start_ticks(self, pid):
        return self._call('start_ticks',pid)

    def __getattr__(self, name):
        return getattr(self.original,name)


def retain_readbacks(path, ops, error):
    # The observation never replaces a failed ownership check or authorizes signalling.
    if not path.exists():
        BOUND['write'](path,dict(error=repr(error),readbacks=ops.readbacks))


def supervisor_argv(mode, output, plan):
    return [str(BOUND['PYTHON']),str(HERE),'--supervise',mode,
            '--admission',plan['admission_path'],'--output',str(output)]


def process_witness(pid, command, invocation, cgroup, ops):
    require(pid>1 and ops.cmdline(pid)==command, 'Exact owned process command')
    ticks=ops.start_ticks(pid)
    require(ticks and pid in ops.cgroup_pids(cgroup), 'Exact owned process start/cgroup')
    return dict(pid=pid,start_ticks=ticks,command=command,invocation_id=invocation,cgroup=cgroup)


def verify_profiler(output, ops, owner, command, *, require_live):
    start=json.loads((output/'profiler-start.json').read_text())
    require(start['command']==command and start['invocation_id']==owner['invocation_id']
            and start['cgroup']==owner['control_group'] and start['pid']!=owner['main_pid'],
            'Pinned profiler child/parent epoch')
    exit_path=output/'profiler-exit.json'
    if not require_live and exit_path.exists():
        ended=json.loads(exit_path.read_text())
        require(all(ended[k]==v for k,v in start.items()) and ended['returncode']==0,
                'Exact owned profiler normal exit')
        require(ops.start_ticks(start['pid'])!=start['start_ticks'], 'Original profiler process exited')
        return dict(start=start,normal_exit=ended)
    actual=process_witness(start['pid'],command,owner['invocation_id'],owner['control_group'],ops)
    require(actual==start, 'Actual pinned profiler child unchanged')
    return dict(start=start,live_readback=actual)


def supervise(mode, output, plan):
    BOUND['validate'](plan)
    require(output==Path(plan['artifact_root']).resolve()/mode, 'Exact supervisor output')
    require('INVOCATION_ID' in os.environ, 'Actual supervisor invocation')
    resource.setrlimit(resource.RLIMIT_FSIZE,(BOUND['FILE_LIMIT'],BOUND['FILE_LIMIT']))
    helpers=BOUND['inherited_parent']()
    ops=helpers['Ops']()
    unit='grpo-lab-'+plan['session_prefix']+'-'+mode+'.service'
    cgroup=Path('/proc/self/cgroup').read_text().split('0::',1)[1].strip()
    require(unit in Path(cgroup).parts, 'Exact supervisor cgroup')
    invocation=os.environ['INVOCATION_ID']
    supervisor=process_witness(os.getpid(),supervisor_argv(mode,output,plan),invocation,cgroup,ops)
    BOUND['write'](output/'supervisor-start.json',supervisor)
    command=BOUND['profile_argv'](mode,output,plan)
    child=subprocess.Popen(command,close_fds=True)
    profiler=process_witness(child.pid,command,invocation,cgroup,ops)
    BOUND['write'](output/'profiler-start.json',profiler)
    began=time.monotonic()
    app=None
    while time.monotonic()-began<44:
        if app is None and (output/'app-start.json').exists():
            app=json.loads((output/'app-start.json').read_text())
            actual=process_witness(app['pid'],command[-8:],invocation,cgroup,ops)
            require(all(actual[k]==app[k] for k in ('pid','start_ticks','invocation_id'))
                    and cgroup in app['cgroup'] and app['CPU_affinity']==[46], 'Supervisor exact application child')
            BOUND['write'](output/'supervisor-app-start.json',dict(supervisor=supervisor,profiler=profiler,application=app))
        code=child.poll()
        if code is not None and not (output/'profiler-exit.json').exists():
            BOUND['write'](output/'profiler-exit.json',dict(profiler,returncode=code,at_monotonic_ns=time.monotonic_ns()))
        if app is not None and (output/'app-terminal.json').exists() and code is not None:
            terminal=json.loads((output/'app-terminal.json').read_text())
            require(all(terminal[k]==app[k] for k in app)
                    and terminal['status']=='NORMAL_APPLICATION_COMPLETION' and code==0,
                    'Exact normal application and profiler completion')
            BOUND['write'](output/'supervisor-terminal.json',dict(supervisor=supervisor,application=terminal,profiler_returncode=code))
            return
        if app is not None and not (output/'app-terminal.json').exists():
            require(ops.start_ticks(app['pid'])==app['start_ticks']
                    and ops.cmdline(app['pid'])==command[-8:]
                    and app['pid'] in ops.cgroup_pids(cgroup), 'Application retained through profiler stop')
        time.sleep(.05)
    raise RuntimeError('Bounded supervisor application/profiler completion deadline')


TREE, SOURCE_SEAMS=prepared_tree()
BOUND=dict(__file__=str(HERE),__name__='_grpo31_CPU_capability_supervisor_v3',
           supervisor_argv=supervisor_argv,ObservedOps=ObservedOps,
           verify_profiler=verify_profiler,retain_readbacks=retain_readbacks)
exec(compile(TREE,str(FROZEN),'exec'),BOUND)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--app',choices=['range64','duration30'])
    parser.add_argument('--supervise',choices=['range64','duration30'])
    parser.add_argument('--admission',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    require(sum(bool(v) for v in (args.run,args.app,args.supervise))<=1, 'Single capability route')
    if not (args.run or args.app or args.supervise):
        print('{"status":"DEFAULT_OFF","profiler_launches":0,"service_launches":0}')
        return
    require(args.admission is not None, 'Explicit root admission')
    plan=json.loads(args.admission.read_text())
    require(plan['admission_path']==str(args.admission.resolve()), 'Exact runtime authority path')
    if args.supervise:
        supervise(args.supervise,args.output.resolve(),plan)
    elif args.app:
        BOUND['application'](args.app,args.output.resolve(),plan)
    else:
        print(json.dumps(BOUND['run'](plan)))


if __name__=='__main__':
    main()
