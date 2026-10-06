"""Three streamed norm components on saved learner inputs; no policy or optimizer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType, SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]; LAB = ROOT / 'grpo_workstation_lab'
IDENT = 'ACTOREAGERNATIVENORM32768COMPONENT1'
UNIT = 'grpo-lab-actoreagernativenorm32768component1.service'
OUT = LAB / 'experiments' / IDENT
CASES = ({'name': 'weighted5376', 'row_index': 0, 'stem': 'layers.0.input_layernorm', 'width': 5376, 'heads': 1, 'weighted': True},
    {'name': 'weightedQ512', 'row_index': 51, 'stem': 'layers.5.self_attn.q_norm', 'width': 512, 'heads': 32, 'weighted': True},
    {'name': 'unweightedV512', 'row_index': 54, 'stem': 'layers.5.self_attn.v_norm', 'width': 512, 'heads': 4, 'weighted': False})
CONTRACT = {'cases': list(CASES), 'sequence_rows': 32768, 'token_chunk': 1024, 'checkpoint_chunks': 32,
    'forward': 'installed_torch.ops._C.rms_norm', 'backward': 'unchanged_previous_local_Torch_VJP',
    'CPU_saved_tensor_hooks': 'pageable_save_on_cpu', 'native_GPU_scratch_cache_bytes': 306561024,
    'scratch_cache_scope': 'Synthetic scratch allocation in the real native current-layer cache, not packed checkpoint values.',
    'input_scope': 'Saved actual factory19 pre-norm row repeated over synthetic32768 sequence and selected heads.',
    'optimizer_steps': 0, 'full_model_loaded': False, 'fullmodel32768_backward_qualified': False}


def require(ok, message):
    if not ok: raise RuntimeError(message)


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read_json(path): return json.loads(Path(path).read_text())


def preflight(path):
    manifest = read_json(path); req = manifest['resource_request']
    require(manifest['id'] == IDENT and manifest['unit'] == UNIT and manifest['component_contract'] == CONTRACT,
        'Exact native norm component contract required')
    require(req['physical_gpu_indices'] == [0,1,5] and req['ports'] == [29765] and req['docker_slots'] == 0
        and req['cpu_threads'] == 12 and req['host_ram_peak_gib_estimate'] == 24
        and req['host_ram_reserve_gib'] == 8 and req['per_gpu_peak_vram_gib_estimate'] == 8,
        'Exact bounded three5090 component resource scope required')
    require(manifest['optimizer_steps'] == 0 and manifest['full_model_loaded'] is False
        and manifest['qualified_for_optimizer'] is False, 'No policy/update qualification permitted')
    for relative, expected in manifest['source_sha256'].items():
        require(digest(ROOT / relative) == expected, 'Component source changed: ' + relative)
    receipt = read_json(ROOT / manifest['row_receipt'])
    require(receipt['artifact_sha256'] == digest(ROOT / manifest['row_artifact'])
        and receipt['policy_outputs_replaced'] is False and receipt['hook_calls'] == 842,
        'Actual saved norm-input receipt differs')
    return manifest


def execution_gate(path):
    manifest = preflight(path)
    require(Path(path).resolve() == OUT / 'manifest.json', 'Exact create-only root required')
    require(os.environ.get('QAT_LAB_GPU_LEASE') == '1' and os.environ.get('CUDA_VISIBLE_DEVICES') == '0,1,5'
        and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and os.environ.get('WORLD_SIZE') == '3',
        'Exact root-owned5090 lease required')
    admission = read_json(OUT / 'parent_admission_v1.json')
    require(admission['root_authorized_once'] is True and admission['manifest_sha256'] == digest(path), 'Root admission differs')
    deadline = time.monotonic() + 30
    while not (OUT / 'parent_owned_v1.json').exists() and time.monotonic() < deadline: time.sleep(.1)
    import qat_bf16_context32k_backward_v5 as controls
    FunctionType(controls.original_owner_gate.__code__, {**controls.__dict__, 'UNIT':UNIT, 'RUN_ID':IDENT})(
        manifest, read_json(OUT / 'parent_owned_v1.json'))
    return manifest


def selected_rows(path):
    import torch
    rows = torch.load(path, map_location='cpu', weights_only=True)['rows']; result=[]
    for case in CASES:
        row=rows[case['row_index']]
        require(row['stem'] == case['stem'] and tuple(row['input'].shape) == (case['width'],)
            and row['input'].dtype == torch.bfloat16 and ('weight' in row) == case['weighted'], 'Exact saved actual norm row differs')
        result.append(row)
    return result


def preload_scratch(native, device):
    import torch
    # An allocation with the same measured packed-cache limit exercises the
    # actual cache owner and release; its bytes are explicitly synthetic.
    scratch=torch.empty(native.GPU_LAYER_LIMIT_BYTES, dtype=torch.uint8, device=device)
    native._cache_current_layer(device.index, 0, ('norm_component_scratch',), (scratch,))
    del scratch
    cache=native.cache_readout()
    require(cache['GPU_current_layer_bytes'] == native.GPU_LAYER_LIMIT_BYTES, 'Full native scratch cache not live')
    return cache


def run(path):
    manifest=execution_gate(path)
    import torch
    import qat_actor_eager_native_norm_forward_v2 as norm
    import qat_actor_literal_norm_forward_v1 as previous
    import qat_actor_native_marlin_linear_v4 as native
    import qat_load_probe as identities
    from learner_suffix_discriminator_v2 import atomic_new_json
    rank=int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank)
    require(torch.cuda.device_count()==3,'Exactly three5090 devices required')
    expected=[identities.EXPECTED_GPUS[i] for i in (0,1,5)]
    assertion=FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__,'EXPECTED_GPUS':expected})
    identity=FunctionType(identities.verify_rank_gpu.__code__, {**identities.__dict__,'EXPECTED_GPUS':expected,'assert_rank_gpu_identity':assertion})(rank)
    metadata={'rank':rank,**identity,'worker_pid':os.getpid(),
        'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'],
        'component_contract':CONTRACT,'source_sha256':manifest['source_sha256'],'optimizer_steps':0,'full_model_loaded':False}
    atomic_new_json(OUT/f'rank_{rank}_started.json',metadata)
    old_flag=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction; started=time.monotonic()
    native.clear_native_marlin_caches(); checks=[]
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        device=torch.device('cuda',rank); rows=selected_rows(ROOT/manifest['row_artifact'])
        for case,row in zip(CASES,rows):
            width,heads=case['width'],case['heads']; shape=(1,32768,width) if heads==1 else (1,32768,heads,width)
            x=row['input'].to(device).reshape(*([1]*(len(shape)-1)),width).expand(shape).clone().requires_grad_()
            weight=row['weight'].to(device) if case['weighted'] else None
            before=weight.clone() if weight is not None else None
            module=SimpleNamespace(with_scale=case['weighted'],weight=weight,eps=1e-6,_actor_eager_norm_stem=case['stem'])
            with torch.no_grad(): baseline=norm.previous.native_reference(x.detach(),weight,1e-6)
            cache_before_cat=preload_scratch(native,device)
            with torch.autograd.graph.save_on_cpu(pin_memory=False): actual=norm.chunked_forward(module,x)
            require(torch.equal(actual,baseline), 'Actual C native wholematrix/chunk forward differs')
            cache_after_cat=native.cache_readout(); require(cache_after_cat['GPU_current_layer_bytes']==0,'Native scratch cache not released beforecat')
            del baseline
            pattern=((torch.arange(width,device=device)%17).float()-8).div(8).to(torch.bfloat16)
            go=pattern.reshape(*([1]*(len(shape)-1)),width).expand(shape)
            cache_before_VJP=preload_scratch(native,device); actual.backward(go)
            require(native.cache_readout()['GPU_current_layer_bytes']==0,'Native scratch cache not released beforeVJP')
            chunks=[]; old=previous.preweight_round if case['weighted'] else previous.native_rsqrt
            for index,part in enumerate(x.detach().split(1024,dim=1)):
                rx=part.clone().requires_grad_(); ref=old(SimpleNamespace(eps=1e-6,weight=weight),rx); ref.backward(go[:,index*1024:(index+1)*1024])
                require(torch.equal(x.grad[:,index*1024:(index+1)*1024],rx.grad),'Previous samechunk Torch VJP differs')
                chunks.append({'index':index,'samechunk_previous_VJP_exact':True}); del rx,ref
            require(torch.isfinite(x.grad).all().item() and x.grad.float().abs().sum().item()>0,'Finite nonzero norm input gradients required')
            require(weight is None or (weight.grad is None and torch.equal(weight,before)),'Frozen own norm weight changed')
            checks.append({**case,'synthetic_sequence_tokens':32768,'checkpoint_chunks':32,'direct_C_native_forward_wholematrix_exact':True,
                'previous_local_Torch_input_VJP_exact':True,'finite_nonzero_input_gradient':True,'frozen_weight_gradient_absent':True,
                'cache_before_cat':cache_before_cat,'cache_after_cat':cache_after_cat,'cache_before_VJP':cache_before_VJP,
                'chunks':chunks,'literal_norm_runtime':norm.norm_readout(),'cache_after_VJP':native.cache_readout()})
            del x,weight,before,actual,go,pattern
        peak=torch.cuda.max_memory_allocated(rank); require(peak<8*1024**3,'Component GPU allocation exceeded8GiB')
        atomic_new_json(OUT/f'rank_{rank}_result.json',{**metadata,'status':'actor_eager_native_norm32768_component_complete',
            'checks':checks,'all3cases_C_native_FW_previous_VJP_and_cache_release_pass':True,
            'peak_cuda_allocated_bytes':peak,'elapsed_seconds':time.monotonic()-started,'fullmodel32768_backward_qualified':False})
    except Exception:
        atomic_new_json(OUT/f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40)}); raise
    finally:
        native.clear_native_marlin_caches(); torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=old_flag


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--manifest',type=Path,required=True); parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    if args.preflight_only: preflight(args.manifest)
    else: run(args.manifest)
