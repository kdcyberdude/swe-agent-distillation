"""Same passive M2 observer, spanning actual execute_model -> sample_tokens."""
import ast,copy,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('baseline32k-vllm-head-gap-runtime-v2.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='775aa4d71d3a42456b89aa13d9b0a3cbc98402b58d7631bdadb44442dc149777':
    raise ValueError('Frozen v2 control and null-dummy guard')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
_v2_attach=attach_profile;_v2_export=export_profile;_v2_capture=request_and_capture


def profile_method():
    # Reuse the exact forward bracket. Successful return keeps its ticket for
    # the real separate sample_tokens callback; original exceptions clear it.
    tree=_old_method();fn=tree.body[0];original=copy.deepcopy(fn)
    init=ast.parse('_grpo31_execution_probe = getattr(self, "_grpo31_decode_profile", None)').body
    handler=ast.parse('try:\n    pass\nexcept BaseException:\n    if _grpo31_execution_probe:\n        _grpo31_execution_probe.complete()\n    raise').body[0].handlers
    fn.body=init+[ast.Try(body=fn.body,handlers=handler,orelse=[],finalbody=[])]
    inverse=copy.deepcopy(fn);inverse.body=copy.deepcopy(fn.body[1].body)
    require(ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False),
        'Whole actual execution inverse except failure ticket cleanup')
    return ast.fix_missing_locations(tree)


def sample_tokens_method():
    tree=ast.parse(frozen(STAGED,STAGED_SHA));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GPUModelRunner')
    fn=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='sample_tokens'))
    original=copy.deepcopy(fn)
    require(sum(isinstance(n,ast.Call) and ast.unparse(n.func)=='self.sample' for n in ast.walk(fn))==1,
        'Actual separate native callback calls original sample method once')
    init=ast.parse('_grpo31_sampling_probe = getattr(self, "_grpo31_decode_profile", None)').body
    final=ast.parse('if _grpo31_sampling_probe:\n    _grpo31_sampling_probe.complete()').body
    fn.body=init+[ast.Try(body=fn.body,handlers=[],orelse=[],finalbody=final)]
    inverse=copy.deepcopy(fn);inverse.body=copy.deepcopy(fn.body[1].body)
    require(ast.dump(inverse,include_attributes=False)==ast.dump(original,include_attributes=False),
        'Whole actual sampling callback/decorators inverse except ticket cleanup')
    return ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))


def attach_profile(runner):
    import types
    _v2_attach(runner)
    native=sys.modules['vllm.v1.worker.gpu.model_runner'];ns=dict(vars(native))
    exec(compile(sample_tokens_method(),str(_physical)+':actual_sample_tokens_lifecycle','exec'),ns)
    runner._grpo31_gap_original_sample_tokens=runner.sample_tokens
    runner.sample_tokens=types.MethodType(ns['sample_tokens'],runner)


def export_profile(runner):
    _v2_export(runner)
    runner.sample_tokens=runner._grpo31_gap_original_sample_tokens
    del runner._grpo31_gap_original_sample_tokens


def profile_provenance():
    return dict(runtime_sha256=digest(_physical.read_bytes()),observer_sha256=PROFILE_SHA,
        staged_runner_sha256=STAGED_SHA,current_head_sha256=HEAD_SHA,
        method_AST_sha256=digest(ast.dump(profile_method(),include_attributes=False).encode()),
        sample_AST_sha256=digest(ast.dump(sample_method(),include_attributes=False).encode()),
        sample_tokens_AST_sha256=digest(ast.dump(sample_tokens_method(),include_attributes=False).encode()),
        current_head_AST_sha256=digest(ast.dump(head_methods(),include_attributes=False).encode()),
        method_inverse_verified=True,after_load_before_requests=True,max_steps=32,
        max_actual_rows=64,max_seconds=30,max_events=192,
        arithmetic_sampling_sync_copy_and_durable_ack_unchanged=True,
        active_scope='successful execute_model forward through separate actual sample_tokens finally',
        original_exception_and_sampling_early_return_clear_active=True,nonempty_phase_guard_required=True)


def request_and_capture(*args,**kwargs):
    result=_v2_capture(*args,**kwargs)
    path=args[6]/'native-M2'/'decode-profile.json';row=json.loads(content_read(path,cap=262144))
    # JSON already exists and all original output/owner joins already ran.
    # A missing observer phase is a retained diagnostic hold, never zero cost.
    require(row['rows'] and all(set(item['cuda_stages'])=={'vocabulary_head','actual_native_sampler'}
        and all(value is not None and math.isfinite(value) and value>=0 for value in item['cuda_stages'].values())
        and item['cpu_intervals'] for item in row['rows']),
        'Retained phase JSON: actual separate head/sampler/current/q/durable wall coverage required')
    result['decode_profile']['nonempty_phase_coverage_verified']=True
    return result


def main():print('DEFAULT_OFF_ACTUAL_TWO_METHOD_HEAD_GAP_LIFECYCLE')
if __name__=='__main__':main()
