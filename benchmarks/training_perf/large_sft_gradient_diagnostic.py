"""Private warmup-only source seams and bounded same-input attention captures.

This is a diagnostic helper, not a quality controller or GPU launcher. Existing
workers remain untouched. The primary must bind these seams in a new process
with original six-rank leases, strict flags, allocator cap and a <=450s budget.
"""
import ast
import hashlib
import json
from pathlib import Path

LAYERS = (59, 5, 0)


def replace_once(source, before, after):
    if source.count(before) != 1 or after in source:
        raise ValueError('One exact diagnostic seam required')
    changed = source.replace(before, after, 1)
    if changed.replace(after, before, 1) != source:
        raise ValueError('Diagnostic seam inverse failed')
    return changed


def render_binding(source):
    """Track actual module.layer_idx; capture before the unchanged actual VJP."""
    seams = (
        ('        def forward(ctx, q, k, v, window):',
         '        def forward(ctx, q, k, v, window, layer_idx):'),
        ('            ctx.window = window\n',
         '            ctx.window = window\n            ctx.layer_idx = layer_idx\n'),
        ("            with strict('backward', ctx.window):\n                gradients = core.vjp(q, k, v, incoming, ctx.window)",
         "            with strict('backward', ctx.window):\n                _diagnostic.capture(ctx.layer_idx, q, k, v, incoming, ctx.window)\n                gradients = core.vjp(q, k, v, incoming, ctx.window)"),
        ('            return (*gradients, None)', '            return (*gradients, None, None)'),
        ('        return Centered.apply(query, key, value, window), None',
         '        require(type(module.layer_idx) is int and 0 <= module.layer_idx < 60, "Actual layer identity")\n        return Centered.apply(query, key, value, window, module.layer_idx), None'),
    )
    original=source
    for before,after in seams:source=replace_once(source,before,after)
    inverse=source
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    if inverse!=original:raise ValueError('Whole binding inverse failed')
    ast.parse(source);return source


def render_warmup_run(source):
    """Only one genuine warmup optimizer update; no measured/quality exports.

Apply to the original native.run source BEFORE the quality-pilot reader seams.
The exact final transport drain/cleanup tail remains unchanged.
"""
    source=replace_once(source,'            for repetition in range(1000):',
                        '            for repetition in range(1):')
    source=replace_once(source,'        initial_digest = adapter_digest()\n',
                        '        initial_digest = adapter_digest()\n        _diagnostic.initial(locals())\n')
    start="        require(loop_start and loop_stop and loop_stop['monotonic_seconds']-loop_start['monotonic_seconds']>=600,'600 productive seconds')"
    end="        require(policy._group32k_operation is owned_root_method, 'Owned native root forward method')"
    if source.count(start)!=1 or source.count(end)!=1:raise ValueError('Exact diagnostic result boundary required')
    first,last=source.index(start),source.index(end)
    if first>=last:raise ValueError('Diagnostic result boundary order')
    source=source[:first]+'''        require(len(rows) == 1 and rows[0]['warmup'] is True and repetition == 0,
                'Exactly one diagnostic warmup and zero measured updates')
        _diagnostic.completed(rows[0], initial_digest)
        result = dict(schema='large_sft_gradient_warmup_diagnostic_v1', rank=rank,
            rows=rows, diagnostic_complete=True, measured_updates=0,
            optimizer_steps=1, original_adapter_sha256=initial_digest,
            attention_calls=calls, raw_gathers=len(runtime.transport.collectives),
            numerical_qualified=False, training_quality_qualified=False,
            scope='One genuine warmup update only; no measured trajectory or quality export')
'''+source[last:]
    ast.parse(source);return source


class Capture:
    """Copy one tensor at a time to CPU, retain original represented bytes."""
    def __init__(self, output, rank, expected_initial_digest, source_sha256,
                 maximum_bytes=12*2**30):
        self.output=Path(output)
        if not self.output.is_absolute() or not 0<=rank<6:
            raise ValueError('Absolute diagnostic output and actual rank required')
        if len(expected_initial_digest)!=64 or not source_sha256:
            raise ValueError('Pinned initial adapter digest and sources required')
        self.rank=rank;self.expected=expected_initial_digest;self.sources=dict(source_sha256)
        self.maximum_bytes=maximum_bytes;self.bytes=0;self.captured=set();self.initial_verified=False

    def write(self, name, value):
        self.output.mkdir(parents=True,exist_ok=True)
        with (self.output/name).open('x') as stream:
            json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')

    def initial(self, namespace):
        torch=namespace['torch'];digest=namespace['initial_digest']
        record=dict(rank=self.rank,initial_adapter_sha256=digest,
            expected_native_initial_adapter_sha256=self.expected,
            initial_adapter_match=digest==self.expected,source_sha256=self.sources,
            input_ids_sha256=hashlib.sha256(namespace['ids'].detach().cpu().numpy().tobytes()).hexdigest(),
            fixture_sha256=hashlib.sha256(namespace['fixture_path'].read_bytes()).hexdigest(),
            loss_start=namespace['example']['loss_start'],target_tokens=len(namespace['target_positions']),
            loss_world_size_scale=6,global_target_tokens=namespace['fixture']['global_target_tokens'],
            use_cache=False,gate_up_cache=False,CPU_RNG_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            CUDA_RNG_sha256=hashlib.sha256(torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest())
        self.write(f'rank{self.rank}.initial-diagnostic.json',record)
        if digest!=self.expected:raise ValueError('Initial adapters differ from retained native control')
        self.initial_verified=True

    def capture(self, layer, q, k, v, incoming, window):
        if not self.initial_verified:raise ValueError('Initial identity must precede execution')
        if self.rank!=2 or layer not in LAYERS or layer in self.captured:return
        tensors=dict(Q=q,K=k,V=v,gO=incoming)
        wanted=sum(x.numel()*x.element_size() for x in tensors.values())
        if self.bytes+wanted>self.maximum_bytes:raise MemoryError('Bounded diagnostic write budget')
        from safetensors.torch import save_file
        manifest=dict(rank=self.rank,layer=layer,window=window,scale=1.0,
            dropout=0.0,stage='Immediately before actual candidate core.vjp',
            source_sha256=self.sources,tensors={})
        for name,value in tensors.items():
            path=self.output/f'rank2.layer{layer}.{name}.safetensors'
            if path.exists():raise ValueError('Preserve previous capture')
            cpu=value.detach().cpu().contiguous()
            save_file({name:cpu},str(path));del cpu
            with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            manifest['tensors'][name]=dict(path=str(path),sha256=digest,
                shape=list(value.shape),stride=list(value.stride()),dtype=str(value.dtype),
                logical_bytes=value.numel()*value.element_size())
        self.write(f'rank2.layer{layer}.manifest.json',manifest)
        self.bytes+=wanted;self.captured.add(layer)

    def completed(self, row, initial_digest):
        if not self.initial_verified or initial_digest!=self.expected or not row['warmup']:
            raise ValueError('Completed diagnostic identity differs')
        if self.rank==2 and self.captured!=set(LAYERS):
            raise ValueError('All three declared boundary captures required')
        self.write(f'rank{self.rank}.diagnostic-summary.json',dict(
            rank=self.rank,diagnostic_complete=True,warmup_optimizer_updates=1,
            measured_updates=0,initial_adapter_sha256=initial_digest,
            captured_layers=sorted(self.captured),captured_logical_bytes=self.bytes,
            row=row,numerical_qualified=False,training_quality_qualified=False))


def render_local_gradients(source):
    return replace_once(source,
        '    if not namespace["plan"].get("capture_local_gradients") or namespace["repetition"] == 0:',
        '    if not namespace["plan"].get("capture_local_gradients"):')


def validate_plan(plan):
    import large_sft_run as base
    allowed=('joined_pack','fused_fw_native_bw','native_fw_joined_bw','dual_flash','native_pack','local_dual_native')
    if (plan['mode']!='warmup_diagnostic' or plan['attention'] not in allowed
        or not isinstance(plan['root_admission'].get('attempt_id'),str)
        or not plan['root_admission']['attempt_id']
        or plan['updates']!=1 or plan['measured_updates']!=0
        or plan['capture_local_gradients'] is not True
        or plan['diagnostic_capture_layers']!=list(LAYERS)
        or plan['diagnostic_capture_rank']!=2
        or not 0<plan['diagnostic_maximum_bytes']<=12*2**30
        or plan['cost']['worker_seconds']>450 or plan['cost']['controller_seconds']>480
        or any(value!=22*2**30 for value in plan['cost']['allocator_bytes'].values())):
        raise ValueError('Exact bounded warmup diagnostic plan required')
    base.validate_plan(dict(plan,mode='pilot',attention='native'))
    reference=json.loads(Path(plan['diagnostic_native_reference']).read_text())
    if (reference.get('schema')!='native_warmup_reference_v1'
        or not reference.get('all_six_initial_state_reference_join')
        or reference.get('initial_adapter_sha256')!=plan['diagnostic_initial_adapter_sha256']
        or len(reference.get('ranks',[]))!=6):
        raise ValueError('Retained matched initial-state native reference required')
    return plan


def private_function(source, namespace, name, filename):
    scope=dict(namespace);exec(compile(source,filename,'exec'),scope)
    return scope[name]


def rank_main(plan, output):
    import inspect
    import os
    import large_sft_run as base
    path=base.RESEARCH/'baseline32k-large-sft-sustained-worker-v1.py'
    native=base.load(path,'warmup_diagnostic_original_native')
    rank=int(os.environ['LOCAL_RANK'])
    capture=Capture(output/'diagnostics',rank,plan['diagnostic_initial_adapter_sha256'],
                    plan['source_sha256'],plan['diagnostic_maximum_bytes'])
    names={'joined_pack':'large_sft_joined_pack_attention.py',
           'fused_fw_native_bw':'large_sft_fused_fw_native_bw_attention.py',
           'native_fw_joined_bw':'large_sft_native_fw_joined_bw_attention.py',
           'dual_flash':'large_sft_dual_flash_attention.py',
           'native_pack':'large_sft_native_pack_attention.py',
           'local_dual_native':'large_sft_local_dual_native_attention.py'}
    provider=base.load(Path(__file__).parent/names[plan['attention']],'diagnostic_actual_provider')
    binding=private_function(render_binding(inspect.getsource(native.attention_binding)),
                             {**native.__dict__,'_diagnostic':capture},'attention_binding',str(__file__)+':binding')
    local=private_function(render_local_gradients(inspect.getsource(base.capture_local_gradients)),
                           base.__dict__,'capture_local_gradients',str(__file__)+':warmup_local_gradients')
    source=render_warmup_run(inspect.getsource(native.run))
    source=replace_once(source,'    witness = rank_leases(output, plan)',
                        '    witness = _check_rank_lease(output, plan)')
    source=replace_once(source,"        candidate = load(HERE / 'baseline32k-large-natural-attention-v1.py', 'attention32k_natural_long')",
                        '        candidate = _attention_provider')
    source=replace_once(source,'                began_sync = time.monotonic()',
                        '                _capture_warmup_gradients(locals())\n                began_sync = time.monotonic()')
    function=private_function(source,{**native.__dict__,'attention_binding':binding,
        '_diagnostic':capture,'_check_rank_lease':base.check_rank_lease,
        '_attention_provider':provider,'_capture_warmup_gradients':local},'run',str(__file__)+':warmup_run')
    function(plan,output)


def render_controller(source):
    source=replace_once(source,
        '        assert trainer.returncode == 0 and released, "Training failed; inspect retained rank errors"',
        '        assert trainer.returncode == 0, "Diagnostic failed; inspect retained rank errors"')
    source=replace_once(source,
        '        assert all(r["cleanup_complete"] and r["optimizer_steps"] >= plan["updates"] for r in results)',
        '        assert all(r["cleanup_complete"] and r["diagnostic_complete"] and r["measured_updates"] == 0 and r["optimizer_steps"] == 1 for r in results)')
    source=replace_once(source,
        '        summary.update(passed=True, updates=results[0]["optimizer_steps"], numerical_qualified=False,\n                       training_quality_qualified=False)',
        '        summary.update(passed=True, diagnostic_complete=True, measured_updates=0, warmup_optimizer_updates=1, numerical_qualified=False,\n                       training_quality_qualified=False)')
    ast.parse(source);return source


def controller(plan_path, output):
    import inspect
    import large_sft_run as base
    source=render_controller(inspect.getsource(base.controller))
    function=private_function(source,{**base.__dict__,'validate_plan':validate_plan,
        'ENTRY':Path(__file__).resolve()},'controller',str(__file__)+':diagnostic_controller')
    function(plan_path,output)


def main():
    import argparse
    import sys
    here=Path(__file__).resolve().parent
    sys.path.insert(0,str(here));sys.path.insert(0,str(here/'research'))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rank',action='store_true');args=parser.parse_args()
    if args.rank:rank_main(validate_plan(json.loads(args.plan.read_text())),args.output)
    else:controller(args.plan.resolve(),args.output.resolve())


if __name__=='__main__':main()
