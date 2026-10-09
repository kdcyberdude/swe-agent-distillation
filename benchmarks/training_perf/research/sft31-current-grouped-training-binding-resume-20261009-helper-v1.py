"""Held MLP-chunk binding; original q/v LoRA, native math and dense VJP remain."""
import ast
from contextlib import contextmanager
import hashlib
import importlib.util
import textwrap
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='sft31-current-grouped-training-binding-resume-20261009-'
MODEL=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py'
MODEL_SHA='299f43aa238020eee25c1c1acf9ffcf717c135320fc8e7b0dc7e9716688385b7'
BEFORE='        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))'
AFTER='''        with _grouped_gate_up(self,x):
            intermediate = self.act_fn(self.gate_proj(x)) * self.up_proj(x)
        down_proj = self.down_proj(intermediate)'''


def require(value,message):
    if not value:raise ValueError(message)


def mlp_function(source):
    cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='Gemma4TextMLP')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    lines=source.splitlines(keepends=True)
    return node,''.join(lines[node.lineno-1:node.end_lineno])


def mlp_source_fork(source):
    node,body=mlp_function(source)
    require(body.count(BEFORE)==1 and AFTER not in source,'Exact text MLP intermediate expression')
    changed_body=body.replace(BEFORE,AFTER,1);lines=source.splitlines(keepends=True)
    changed=''.join(lines[:node.lineno-1])+changed_body+''.join(lines[node.end_lineno:])
    require(changed.replace(AFTER,BEFORE,1)==source,'Entire installed model source inverse; vision MLP untouched')
    ast.parse(changed);return changed,changed_body


@contextmanager
def training_binding(native,enabled):
    source=MODEL.read_text()
    require(hashlib.sha256(source.encode()).hexdigest()==MODEL_SHA,'Exact installed current model implementation')
    changed,body=mlp_source_fork(source)
    path=HERE/(PREFIX+'reuse-helper-v1.py');spec=importlib.util.spec_from_file_location('private_training_sibling_lifetime',path)
    reuse=importlib.util.module_from_spec(spec);spec.loader.exec_module(reuse)
    restored=[];policy_installed=False
    stats=dict(enabled=enabled,model_source_inverse=True,model_original_sha256=MODEL_SHA,
        model_fork_sha256=hashlib.sha256(changed.encode()).hexdigest(),installed_MLPs=0,
        policy_parameter_and_module_identity_unchanged=False,MLP_methods_restored=False,
        original_percall_dense_inputVJP_unchanged=True,LoRA_and_FSDP_scheduler_unchanged=True,
        interrupted_exception_types={},reuse=None)
    with reuse.sibling_output_reuse(native,enabled) as (reuse_stats,begin,end):
        stats['reuse']=reuse_stats
        @contextmanager
        def tile(module,inputs):
            gate,up=(m._actor_native_marlin_spec for m in (module.gate_proj,module.up_proj))
            group=dict(path=gate['path'],stems=list(gate['group_stems']))
            require(gate['path']==up['path'] and gate['checkpoint_stat']==up['checkpoint_stat']
                and gate['group_stems']==up['group_stems'] and gate['group_shape']==up['group_shape']==(43008,5376)
                and gate['shape']==up['shape']==(21504,5376)
                and gate['output_slice']==(0,21504) and up['output_slice']==(21504,43008),'Original gate/up grouped key and complementary slices')
            begin(group,inputs)
            try:yield
            except BaseException as exc:
                name=type(exc).__name__;stats['interrupted_exception_types'][name]=stats['interrupted_exception_types'].get(name,0)+1
                end(interrupted=True);raise  # Preserve checkpoint early-stop and real failures.
            else:end()

        def install(policy):
            nonlocal policy_installed
            require(not policy_installed and len(policy.text_model.layers)==60,'Install once on original sixty-layer policy')
            parameters={name:id(p) for name,p in policy.named_parameters()}
            modules={name:id(m) for name,m in policy.named_modules()};keys=tuple(policy.state_dict())
            for layer in policy.text_model.layers:
                module=layer.mlp;original=module._original_forward
                require(Path(original.__code__.co_filename).resolve()==MODEL and original.__name__=='forward',
                    'Original Gemma text MLP function stored by existing recomputed wrapper')
                namespace={**original.__globals__,'_grouped_gate_up':tile}
                exec(compile(textwrap.dedent(body),str(Path(__file__).resolve())+':original_MLP_expression_inverse','exec'),namespace)
                module._original_forward=namespace['forward'];restored.append((module,original));stats['installed_MLPs']+=1
            require(parameters=={name:id(p) for name,p in policy.named_parameters()}
                and modules=={name:id(m) for name,m in policy.named_modules()} and keys==tuple(policy.state_dict()),
                'Only MLP function binding; exact modules/params/state keys remain')
            stats['policy_parameter_and_module_identity_unchanged']=True;policy_installed=True

        try:yield stats,install
        finally:
            for module,original in restored:module._original_forward=original
            stats['MLP_methods_restored']=all(module._original_forward is original for module,original in restored)
            require(stats['MLP_methods_restored'],'Restore every original MLP function on success/failure')
