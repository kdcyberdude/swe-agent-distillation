"""Independent three-worker no-model attention discriminator on root-pinned real QKV."""

import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import actor_compiled_qknorm_rope_cuda_v1 as previous
from genuine_attention_tile_capture_v1 import file_hash, tensor_hash

ROOT = previous.ROOT
IDENT = 'BF16ACTUALATTENTIONTILEGPU1'
UNIT = 'grpo-lab-bf16actualattentiontilegpu1.service'
OUT = ROOT / 'grpo_workstation_lab/experiments' / IDENT
ARMS = ('QK_plus_carry', 'GELU_plus_QK_plus_carry')


def require(value, message):
    if not value:
        raise ValueError(message)


def pinned_input(manifest):
    """Verify real input and exact completed parent receipt before CUDA."""
    import torch
    spec = manifest['attention_capture_input']
    path = Path(spec['path']).resolve()
    parent_spec = manifest['captured_parent_manifest']
    parent_path = Path(parent_spec['path']).resolve()
    parent_result_spec = manifest['captured_parent_result']
    result_path = Path(parent_result_spec['path']).resolve()
    require(file_hash(parent_path) == parent_spec['sha256']
        and file_hash(result_path) == parent_result_spec['sha256']
        and file_hash(path) == spec['sha256'], 'Root-pinned attention inputs/parent bytes differ')
    parent, result = json.loads(parent_path.read_text()), json.loads(result_path.read_text())
    require(parent_path.name == 'manifest.json' and parent['id'] == 'GENUINEEPISODEWORLD3REPLAY6'
        and result_path == parent_path.parent/'rank_0_result.json'
        and result.get('status') == 'genuine_segment23_actor_QK_carry_two_arm_complete'
        and result.get('rank') == 0 and result.get('segment_index') == 23
        and result.get('combined_tokens') == 14657 and result.get('action_tokens') == 935
        and result.get('allow_bf16_reduced_precision_reduction') is False
        and [p.get('arm') for p in result['phases']] == list(ARMS), 'Exact completed original parent required')
    arm = spec['arm']
    require(arm in ARMS and path == parent_path.parent/f'rank_0_attention_inputs_{arm}.pt'
        and any(r['path'] == str(path) and r['sha256'] == spec['sha256'] and r['arm'] == arm
                for r in result['attention_captures']), 'Exact parent capture receipt required')
    data = torch.load(path, weights_only=True, map_location='cpu')
    provenance = data['provenance']
    require(data['kind'] == 'genuine_segment23_attention_capture_v1' and data['arm'] == arm
        and provenance['manifest_path'] == str(parent_path)
        and provenance['manifest_sha256'] == parent_spec['sha256']
        and all(provenance[k] == result[k] for k in ('rollout_id','native_request_id',
                    'complete_capture_join_sha256','uuid','invocation_id','rank'))
        and provenance['native_request_id'] == 'chatcmpl-873ede6fab7c2841-8f24f0a2'
        and data['tensor_bytes_all_phases'] <= 400*2**20, 'Exact genuine capture provenance required')
    validate_records(data)
    return data


def validate_records(data):
    import torch
    require([r['layer_idx'] for r in data['records']] == [0,5], 'Exactly actual sliding/global layers required')
    for row in data['records']:
        dim, heads, window, kbegin = (256,16,1024,12289) if row['layer_idx'] == 0 else (512,4,None,0)
        full = data['arm'] == ARMS[0]
        qbegin, qend = (13312,14336) if full else (13922,13923)
        require(row['arm'] == data['arm'] and row['head_dim'] == dim and row['window'] == window
            and row['scaling'] == 1.0 and row['query_position'] == 13922
            and row['sequence_tokens'] == 14657 and row['tile_query_range'] == [13312,14336]
            and row['captured_query_range'] == [qbegin,qend] and row['KV_range'] == [kbegin,14336]
            and row['full_query_tile_captured'] is full, 'Exact captured geometry required')
        shapes = {'query':(1,32,qend-qbegin,dim),'output':(1,32,qend-qbegin,dim),
                  'key':(1,heads,14336-kbegin,dim),'value':(1,heads,14336-kbegin,dim)}
        require(set(row['tensors']) == set(shapes) == set(row['tensor_sha256']), 'Exact QKV/output fields required')
        for name, shape in shapes.items():
            tensor = row['tensors'][name]
            require(tensor.shape == shape and tensor.dtype == torch.bfloat16
                and tensor.device.type == 'cpu' and torch.isfinite(tensor).all()
                and tensor_hash(tensor) == row['tensor_sha256'][name]
                and len(row['original_strides'][name]) == 4
                and all(x >= 0 for x in row['original_strides'][name]), 'Captured tensor shape/dtype/hash differs')
    require(sum(t.numel()*t.element_size() for r in data['records'] for t in r['tensors'].values())
            <= 400*2**20, 'Captured tensors exceed CPU bound')


def past_bounds(row):
    query = row['query_position']
    return (0 if row['window'] is None else query-row['window']+1), query+1


def actor_paged(q, k, v, window, split):
    import torch
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    query = q.transpose(1,2).reshape(1,32,q.shape[-1]).contiguous()
    length, dim, heads = k.shape[2], k.shape[-1], k.shape[1]
    blocks = (length+15)//16
    caches = []
    for value in (k,v):
        cache = torch.zeros(blocks*16,heads,dim,dtype=value.dtype,device=value.device)
        cache[:length].copy_(value.transpose(1,2).reshape(length,heads,dim))
        caches.append(cache.reshape(blocks,16,heads,dim))
    output = torch.empty_like(query)
    kwargs = {}
    if split:
        kwargs = {'seq_threshold_3D':1,'num_par_softmax_segments':16,
            'softmax_segm_output':torch.empty(1,32,16,dim,device=q.device,dtype=torch.float32),
            'softmax_segm_max':torch.empty(1,32,16,device=q.device,dtype=torch.float32),
            'softmax_segm_expsum':torch.empty(1,32,16,device=q.device,dtype=torch.float32)}
    descale = torch.ones((),device=q.device,dtype=torch.float32)
    unified_attention(query,*caches,output,
        torch.tensor([0,1],device=q.device,dtype=torch.int32),1,
        torch.tensor([length],device=q.device,dtype=torch.int32),length,
        1.0,True,(1023,0) if window is not None else (-1,-1),
        torch.arange(blocks,device=q.device,dtype=torch.int32)[None],0.,descale,descale,descale,**kwargs)
    return output.transpose(0,1)[None]


def gpu_tensors(row):
    """Retain actual view strides; original absolute storage offsets are recorded."""
    import torch
    return {name:torch.empty_strided(t.shape,row['original_strides'][name],device='cuda',dtype=t.dtype).copy_(t)
            for name,t in row['tensors'].items()}


def gate():
    path=OUT/'manifest.json'
    manifest=json.loads(path.read_text())
    indices=manifest['resource_request']['physical_gpu_indices']
    require(indices in ([0,1,5],[2,3,4]) and os.environ.get('QAT_LAB_GPU_LEASE')=='1'
        and os.environ.get('CUDA_VISIBLE_DEVICES')==','.join(map(str,indices))
        and os.environ.get('CUDA_DEVICE_ORDER')=='PCI_BUS_ID' and os.environ.get('WORLD_SIZE')=='3'
        and manifest['id']==IDENT and manifest['optimizer_steps']==0
        and manifest['resource_request']['docker_slots']==0, 'Exact root-issued threeGPU mapping/lease required')
    for relative,expected in manifest['source_sha256'].items():
        require(file_hash(ROOT/relative)==expected,'Diagnostic source changed: '+relative)
    admission=json.loads((OUT/'parent_admission_v1.json').read_text())
    require(admission.get('root_authorized_once') is True
        and admission.get('manifest_sha256')==file_hash(path),'Root original diagnostic admission differs')
    deadline=time.monotonic()+30
    while not (OUT/'parent_owned_v1.json').is_file() and time.monotonic()<deadline:
        time.sleep(.1)
    owner=json.loads((OUT/'parent_owned_v1.json').read_text())
    import qat_bf16_context32k_backward_v5 as controls
    FunctionType(controls.original_owner_gate.__code__,{**controls.__dict__,'UNIT':UNIT,'RUN_ID':IDENT})(manifest,owner)
    return manifest


def run():
    manifest=gate()
    require(manifest.get('allow_bf16_reduced_precision_reduction') is False
        and manifest.get('attention_variants') == ['original_tile','query1_sameKV','query1_pastKV','actor_2D','actor_3D16'],
        'Exact bounded attention discriminator required')
    data = pinned_input(manifest)
    import torch
    import qat_load_probe as identities
    from gemma_tiled_efficient_training_v4 import _attend
    from learner_suffix_discriminator_v2 import atomic_new_json
    expected=[identities.EXPECTED_GPUS[i] for i in manifest['resource_request']['physical_gpu_indices']]
    assertion=FunctionType(identities.assert_rank_gpu_identity.__code__,{**identities.__dict__,'EXPECTED_GPUS':expected})
    verify=FunctionType(identities.verify_rank_gpu.__code__,{**identities.__dict__,'EXPECTED_GPUS':expected,'assert_rank_gpu_identity':assertion})
    rank=int(os.environ['LOCAL_RANK']);torch.cuda.set_device(rank);identity=verify(rank)
    require(manifest['resource_request']['gpu_uuids'] == [r[1] for r in expected] and torch.cuda.device_count()==3,
            'Exact independent root-selected threeGPU identities required')
    metadata={'rank':rank,**identity,'worker_pid':os.getpid(),
        'worker_start_ticks':int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'],'source_sha256':manifest['source_sha256'],
        'optimizer_steps':0,'model_weights_read':False,'full_model_loaded':False,'policy_numerical_qualified':False,
        'input_provenance':data['provenance'],'input_file':manifest['attention_capture_input'],'arm':data['arm'],
        'scope':'Real learner postRoPE QKV; reconstructed actor cache contains exactly those same values. No captured actor QKV/cache/hidden values; no policy or K6 admission.'}
    atomic_new_json(OUT/f'rank_{rank}_started.json',metadata)
    started=time.monotonic();flag=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        results=[]
        with torch.no_grad():
            for row in data['records']:
                tensors=gpu_tensors(row);q,k,v,saved=(tensors[n] for n in ('query','key','value','output'))
                qbegin=row['captured_query_range'][0];kbegin=row['KV_range'][0];position=row['query_position']
                offset=position-qbegin;query=q[:,:,offset:offset+1];saved_query=saved[:,:,offset:offset+1]
                same=_attend(query,k.float(),v.float(),position,kbegin,row['window'],1.)
                begin,end=past_bounds(row);left,right=begin-kbegin,end-kbegin
                pastk,pastv=k[:,:,left:right],v[:,:,left:right]
                cropped=_attend(query,pastk.float(),pastv.float(),position,begin,row['window'],1.)
                two=actor_paged(query,pastk,pastv,row['window'],False)
                three=actor_paged(query,pastk,pastv,row['window'],True)
                comparisons={'saved_original_query_vs_query1_sameKV':previous.compare(saved_query,same),
                    'query1_sameKV_vs_query1_pastKV':previous.compare(same,cropped),
                    'query1_pastKV_vs_actor_2D':previous.compare(cropped,two),
                    'query1_pastKV_vs_actor_3D16':previous.compare(cropped,three),
                    'actor_2D_vs_actor_3D16':previous.compare(two,three)}
                if row['full_query_tile_captured']:
                    original=_attend(q,k.float(),v.float(),qbegin,kbegin,row['window'],1.)
                    comparisons['original_tile_vs_saved_output']=previous.compare(original,saved)
                    comparisons['original_tile_query_vs_query1_sameKV']=previous.compare(original[:,:,offset:offset+1],same)
                    del original
                results.append({'layer_idx':row['layer_idx'],'head_dim':row['head_dim'],'window':row['window'],
                    'captured_query_range':row['captured_query_range'],'original_KV_range':row['KV_range'],
                    'cropped_past_KV_range':[begin,end],'original_strides':row['original_strides'],
                    'reconstructed_GPU_strides':{name:list(t.stride()) for name,t in tensors.items()},
                    'original_data_ptr_mod256':row['original_data_ptr_mod256'],
                    'reconstructed_GPU_data_ptr_mod256':{name:t.data_ptr()%256 for name,t in tensors.items()},
                    'comparisons':comparisons,'actor_forms':'2D and explicit16segment3D; no captured actor batching/cache metadata'})
                del tensors,q,k,v,saved,query,saved_query,pastk,pastv,same,cropped,two,three
            torch.cuda.synchronize(rank)
        atomic_new_json(OUT/f'rank_{rank}_result.json',{**metadata,'status':'genuine_real_attention_tile_discriminator_complete',
            'layers':results,'elapsed_seconds':time.monotonic()-started,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'unchanged_policy_score_thresholds':{'mean_abs':.02,'max_abs':.1},
            'interpretation':'Interpret tile shape only after original_tile_vs_saved_output exact. Query/cropped/cache operator differences alone do not prove end-to-end actor outlier cause.'})
    except Exception:
        atomic_new_json(OUT/f'rank_{rank}_failure.json',{**metadata,'error':traceback.format_exc(limit=40)})
        raise
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=flag


if __name__=='__main__':
    run()
