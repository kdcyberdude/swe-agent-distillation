"""Private same-M2 actor with passive decode head/sampler/receipt timings."""
import ast
import copy
import hashlib
from pathlib import Path

_physical=Path(__file__).resolve()
_prior=_physical.with_name('baseline32k-vllm-batch-runtime-v2.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='166d7f4b36c6d9da172bdad957caf61e2155bc7bfd4a5eea798d12fca61b9bf4':
    raise ValueError('Frozen same-M2 profile runtime')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
PROFILE=HERE/'baseline32k-vllm-head-gap-observer-v1.py'
PROFILE_SHA='95aa58a01cfc33cacb3d0bbe6c68e98d5223c62eb066a6280292eabb014fdb22'
HEAD=ADAPTERS/'native_current_head_capture_v1.py'
HEAD_SHA='c567cc498061b18ebb9f14b3e6666d0fce528f391ba4aa1b81fe0113fdfbe154'
_old_method=profile_method
_old_attach=attach_profile
_old_export=export_profile


def profile_method():
    tree=_old_method()
    fn=tree.body[0]
    before=copy.deepcopy(fn)
    init=ast.parse('_grpo31_body_probe = getattr(self, "_grpo31_decode_profile", None)').body
    body=copy.deepcopy(fn.body)
    finish=ast.parse('if _grpo31_body_probe:\n    _grpo31_body_probe.complete()').body
    fn.body=init+[ast.Try(body=body,handlers=[],orelse=[],finalbody=finish)]
    inverse=copy.deepcopy(fn);inverse.body=copy.deepcopy(fn.body[1].body)
    require(ast.dump(inverse,include_attributes=False)==ast.dump(before,include_attributes=False),
        'Whole native execution inverse except bounded measurement cleanup')
    return ast.fix_missing_locations(tree)


def sample_method():
    tree=ast.parse(frozen(STAGED,STAGED_SHA))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GPUModelRunner')
    fn=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='sample'))
    original=copy.deepcopy(fn)
    changes=[]
    class Head(ast.NodeTransformer):
        def visit_Call(self,node):
            node=self.generic_visit(node)
            if ast.unparse(node.func)=='self.model.compute_logits':
                original_call=copy.deepcopy(node)
                measured=ast.Call(func=ast.Attribute(value=ast.Name(id='_grpo31_sample_probe',ctx=ast.Load()),attr='stage_call',ctx=ast.Load()),
                    args=[ast.Constant('vocabulary_head'),copy.deepcopy(node.func),*node.args],keywords=node.keywords)
                replacement=ast.IfExp(test=ast.Name(id='_grpo31_sample_probe',ctx=ast.Load()),body=measured,orelse=node)
                changes.append((replacement,original_call))
                return replacement
            return node
    fn=Head().visit(fn)
    fn.body.insert(0,ast.parse('_grpo31_sample_probe = getattr(self, "_grpo31_decode_profile", None)').body[0])
    inverse=copy.deepcopy(fn);inverse.body.pop(0)
    class Undo(ast.NodeTransformer):
        def visit_IfExp(self,node):
            if isinstance(node.test,ast.Name) and node.test.id=='_grpo31_sample_probe':return node.orelse
            return self.generic_visit(node)
    inverse=Undo().visit(inverse)
    require(len(changes)==1 and ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False),
        'Exact vocabulary-head stage inverse; original sampler/hooks untouched')
    return ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))


def head_methods():
    raw=frozen(HEAD,HEAD_SHA)
    tree=ast.parse(raw)
    originals={n.name:copy.deepcopy(n) for n in tree.body if isinstance(n,ast.FunctionDef)
        and n.name in ('observe_native_call','capture_postprocess')}
    methods=[];counts={}
    class Calls(ast.NodeTransformer):
        def visit_Call(self,node):
            node=self.generic_visit(node)
            key=ast.unparse(node.func)
            labels={'raw_bytes':'raw_logits_existing_D2H', 'independent_logprob':'independent_FP32_current_density',
                'hashlib.sha256':'raw_logits_CPU_sha256', 'source.sha':'existing_manifest_or_receipt_file_sha256',
                '_original_postprocess':'ordinary_actual_q_postprocess'}
            if key=='original':label='actual_native_sampler';method='stage_call'
            elif key in labels:label=labels[key];method='cpu_call'
            else:return node
            counts[key]=counts.get(key,0)+1
            extra=[]
            if key=='hashlib.sha256':
                extra=[ast.keyword(arg='byte_count',value=ast.Call(func=ast.Name(id='len',ctx=ast.Load()),args=[copy.deepcopy(node.args[0])],keywords=[]))]
            elif key=='source.sha' and 'manifest.json' in ast.unparse(node.args[0]):
                label='immutable_actor_manifest_file_sha256'
                extra=[ast.keyword(arg='byte_count',value=ast.Attribute(value=ast.Name(id='_grpo31_head_probe',ctx=ast.Load()),attr='manifest_source_bytes',ctx=ast.Load()))]
            call=ast.Call(func=ast.Attribute(value=ast.Name(id='_grpo31_head_probe',ctx=ast.Load()),attr=method,ctx=ast.Load()),
                args=[ast.Constant(label),copy.deepcopy(node.func),*node.args],keywords=node.keywords+extra)
            return ast.IfExp(test=ast.Name(id='_grpo31_head_probe',ctx=ast.Load()),body=call,orelse=node)
    class Undo(ast.NodeTransformer):
        def visit_IfExp(self,node):
            if isinstance(node.test,ast.Name) and node.test.id=='_grpo31_head_probe':return self.visit(node.orelse)
            return self.generic_visit(node)
    for name,original in originals.items():
        fn=Calls().visit(copy.deepcopy(original))
        inverse=Undo().visit(copy.deepcopy(fn))
        require(ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False),
            'Whole original current-head/postprocess AST inverse')
        methods.append(fn)
    require(counts=={'original':2,'raw_bytes':2,'independent_logprob':1,'hashlib.sha256':2,'source.sha':2,'_original_postprocess':1},
        'Exact current-head phase call sites')
    return ast.fix_missing_locations(ast.Module(body=methods,type_ignores=[]))


def attach_profile(runner):
    import types
    # Same original runner install, but bind the new bounded observer class.
    profile=load(PROFILE,PROFILE_SHA)
    profile.DecodeProfile=profile.HeadGapProfile
    old_load=globals()['load']
    def selected_load(path,digest):
        return profile if path==PROFILE and digest==PROFILE_SHA else old_load(path,digest)
    globals()['load']=selected_load
    try:_old_attach(runner)
    finally:globals()['load']=old_load
    observer=runner._grpo31_decode_profile
    native=sys.modules['vllm.v1.worker.gpu.model_runner']
    ns=dict(vars(native));exec(compile(sample_method(),str(_physical)+':head_stage','exec'),ns)
    runner._grpo31_gap_original_sample=runner.sample
    runner.sample=types.MethodType(ns['sample'],runner)
    head=sys.modules['native_current_head_capture_v1']
    tap=sys.modules['vllm30_v2_capture_tap_v2']
    require(head._manifest['current_head_capture']['policy_version']=='base'
        and tap.capture_postprocess is head.capture_postprocess,'Actual installed BASE current-head module required')
    saved={name:getattr(head,name) for name in ('observe_native_call','capture_postprocess')}
    saved['tap_postprocess']=tap.capture_postprocess;saved['tap_write']=tap._write
    observer.manifest_source_bytes=(head._artifact/'manifest.json').stat().st_size
    head._grpo31_head_probe=observer
    exec(compile(head_methods(),str(_physical)+':head_phase_wall','exec'),vars(head))
    def postprocess(*args,**kwargs):
        return observer.cpu_call('whole_current_and_actual_q_postprocess',head.capture_postprocess,*args,**kwargs)
    def write(kind,*args,**kwargs):
        return observer.cpu_call('durable_token_write:'+kind,saved['tap_write'],kind,*args,**kwargs)
    tap.capture_postprocess=postprocess;tap._write=write
    runner._grpo31_gap_saved=saved


def export_profile(runner):
    head=sys.modules['native_current_head_capture_v1'];tap=sys.modules['vllm30_v2_capture_tap_v2']
    saved=runner._grpo31_gap_saved
    # Existing request finish/copy joins precede event retirement; never add sync.
    _old_export(runner)
    runner.sample=runner._grpo31_gap_original_sample
    for name in ('observe_native_call','capture_postprocess'):setattr(head,name,saved[name])
    tap.capture_postprocess=saved['tap_postprocess'];tap._write=saved['tap_write']
    del head._grpo31_head_probe
    del runner._grpo31_gap_saved;del runner._grpo31_gap_original_sample


def profile_provenance():
    return dict(runtime_sha256=digest(_physical.read_bytes()),observer_sha256=PROFILE_SHA,
        staged_runner_sha256=STAGED_SHA,current_head_sha256=HEAD_SHA,
        method_AST_sha256=digest(ast.dump(profile_method(),include_attributes=False).encode()),
        sample_AST_sha256=digest(ast.dump(sample_method(),include_attributes=False).encode()),
        current_head_AST_sha256=digest(ast.dump(head_methods(),include_attributes=False).encode()),
        method_inverse_verified=True,after_load_before_requests=True,max_steps=32,
        max_actual_rows=64,max_seconds=30,max_events=192,
        arithmetic_sampling_sync_copy_and_durable_ack_unchanged=True)


if __name__=='__main__':print('DEFAULT_OFF_ACTUAL_NATIVE_M2_HEAD_GAP_RUNTIME')
