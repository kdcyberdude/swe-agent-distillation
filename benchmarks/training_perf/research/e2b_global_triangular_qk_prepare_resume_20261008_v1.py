"""Source/metadata-only seal for the retained all8 triangular QK screen."""
import argparse
import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
from e2b_global_triangular_qk_operation_resume_20261008_v1 import POLICY,N,UUID,contract,require,sha,write
from e2b_global_triangular_qk_numerics_resume_20261008_v1 import source

STEM='e2b_global_triangular_qk_'
PREP=HERE/(STEM+'preparation_resume_20261008_v1.json')
PROOF=HERE/(STEM+'source_proof_resume_20261008_v1.json')
MF=HERE/(STEM+'manifest_preparation_resume_20261008_v1.json')
AP=HERE/(STEM+'admitted_plan_resume_20261008_v1.json')
WORKER=HERE/(STEM+'operation_resume_20261008_v1.py')
KERNEL=HERE/(STEM+'kernel_resume_20261008_v1.py')
FIXTURE=ROOT/'benchmarks/results/training_perf/e2b_six_varying_native_update2_capture_v1_r2/worker/rank1-components/attention-cases/global.safetensors'
METADATA=FIXTURE.with_suffix('.json')


def positive_proofs():
    before,after,patches=source(); compile(after,'strict-active-QK-source','exec')
    require(len(patches)==6 and "'BF16_ULP_multiplier':1.5" in after and "'global_RMS_allowance':1e-6" in after
            and "'row_RMSE_multiplier':.0045" in after and 'rms=float(np.sqrt(np.mean(ref*ref)))' in after,
            'Original full raw reference RMS/metric body must remain')
    tiles=(N+63)//64; pairs={(m,n) for m in range(tiles) for n in range(tiles)}
    require(len(pairs)==tiles*tiles and tiles==117 and N-64*(tiles-1)==12, 'Complete partial-edge grid required')
    covered=active=future=computed=skipped=0
    for m,n in pairs:
        rows=range(m*64,min((m+1)*64,N)); lo=n*64; hi=min((n+1)*64,N)
        cells=len(rows)*(hi-lo); covered+=cells
        if n>m: skipped+=cells
        else: computed+=cells
        active+=sum(max(0,min(hi,r+1)-lo) for r in rows)
    future=covered-active
    require(covered==N*N and active==N*(N+1)//2 and computed+skipped==covered and future>skipped,
            'Disjoint dense stores and active/diagonal work proof failed')
    kernel=KERNEL.read_text(); tree=ast.parse(kernel)
    require('if pn > pm:' in kernel and 'result = tl.full((BM, BN), 0., tl.float32)' in kernel
            and 'for chunk in range(512 // BK):' in kernel and 'tl.where(cols[None, :] <= rows[:, None], result, 0.)' in kernel
            and 'result.to(tl.bfloat16)' in kernel and 'head * N * N' in kernel, 'Complete D512/dense positive-zero kernel source differs')
    compile(tree,str(KERNEL),'exec')
    raw=(HERE.parent/'fused_softmax.py').read_text(); node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='attention')
    original=ast.get_source_segment(raw,node)
    seam='scores = torch.matmul(query, key.transpose(2, 3))'
    require(original.count(seam)==1,'Original exact dense QK seam required')
    changed=original.replace(seam,'scores = standalone_triangular_qk(query, key)')
    require(changed.replace('scores = standalone_triangular_qk(query, key)',seam)==original,
            'Softmax/AV/backward source inverse differs')
    bound=2*512*65536**2
    require(bound<2**103 and bound<2**119 and bound<2**127,
            'Finite domain must fit FP32 and BF16 mask-min half-ULPs')
    return dict(status='SOURCE_AND_METADATA_ONLY_POSITIVE_PROOFS_PASS',
        tile_grid=[tiles,tiles,8],per_head_dense_cells=covered,per_head_active_cells=active,
        per_head_future_cells=future,per_head_computed_tile_cells=computed,per_head_skipped_tile_cells=skipped,
        actual8_heads_no_generated_other_heads=True,D512_full_reduction=list(range(0,512,64)),last_tile_extent=12,
        dense_QK_source_inverse_exact=True,strict_metric_source_inverse_exact=True,strict_active_metric_patch_count=len(patches),
        active_metric_before_sha256=hashlib.sha256(before.encode()).hexdigest(),active_metric_after_sha256=hashlib.sha256(after.encode()).hexdigest(),
        mask_equivalence_domain=dict(mask_bits=0xff7f,lower_and_diag_bits=0,QK_abs_bound=65536,
            conservative_dot_bound=bound,FP32_mask_min_half_ULP=2**103,BF16_mask_min_half_ULP=2**119,
            proof='Canonical BF16 minimum plus finite bounded dot rounds to the same BF16 and FP32 value as minimum plus positive zero. Lower/diagonal score arithmetic changes remain subject to the original strict F64 gate.'),
        source_inverse_is_prospective_component_proof_not_SFT_installation=True,
        fixture_payload_read_or_hashed=False,GPU_framework_imports_or_calls=0,numerical_arrays_evaluated=False)


def prepare():
    began=time.monotonic()
    require(os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and os.sched_getaffinity(0)=={44},'Empty CUDA/source CPU44 required')
    require(all(not p.exists() for p in (PREP,PROOF,MF)),'New immutable outputs required')
    metadata=json.loads(METADATA.read_text()); stat=FIXTURE.stat()
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns]==[66308,68481042,308564776,1791388975540484425], 'Original retained fixture stat changed')
    with FIXTURE.open('rb') as stream:
        count=int.from_bytes(stream.read(8),'little'); require(0<count<=8192,'Small fixture header required'); header_raw=stream.read(count)
    header=json.loads(header_raw)
    expected={'query':[1,8,N,512],'key':[1,1,N,512],'value':[1,1,N,512],'mask':[1,1,N,N],
              'output':[1,N,8,512],'upstream_gradient':[1,N,8,512]}
    require(set(header)==set(expected) and all(e['dtype']=='BF16' and e['shape']==expected[k] for k,e in header.items()),
            'True8 represented BF16 retained geometry required')
    require(metadata['kind']=='global' and metadata['head_dim']==512 and metadata['groups']==8
            and metadata['scaling']==1. and metadata['softcap'] is None and metadata['dropout']==0., 'Original global math metadata differs')
    stride=metadata['strides']['query'];require(stride==[N*4096,512,4096,1], 'Actual retained query layout required')
    proof=positive_proofs()
    from e2b_actor_density_v1 import inherited_leases
    import e2b_owner_snapshot_v2
    ownedroots=[ROOT/'benchmarks/training_perf',ROOT/'benchmarks/gpu_setup',ROOT/'grpo_workstation_lab']
    files={Path(__file__).resolve(),WORKER,KERNEL,HERE/(STEM+'numerics_resume_20261008_v1.py'),METADATA,
           HERE/'e2b_query_tiled_attention_readout_resume_20261008.py',HERE/'e2b_gelu_product_backward_readout_resume_20261008.py',
           HERE/'sft31_sdpa_fp64_reference_v1.py',HERE/'sft31_attention_tail_audit_v1.py',HERE.parent/'fused_softmax.py',
           HERE.parent/'softmax_backward.cu',HERE/'e2b-material-next-operation-decision-resume-20261008-v1.json'}
    for module in list(sys.modules.values()):
        file=getattr(module,'__file__',None)
        if isinstance(file,str):
            path=Path(file).resolve()
            if any(path.is_relative_to(root) for root in ownedroots):files.add(path)
    site=next((ROOT/'benchmarks/.venv/lib').glob('python*/site-packages'))
    vendors={}
    for package in ('torch','numpy','triton','safetensors'):
        entries=list(site.glob(package+'-*.dist-info/METADATA'));require(len(entries)==1,'Single pinned vendor distribution required')
        with entries[0].open() as stream: prefix=stream.read(16384)
        vendors[package]=next(line.split(': ',1)[1] for line in prefix.splitlines() if line.startswith('Version: '))
    for package,name in [('torch','version.py'),('numpy','version.py'),('triton','__init__.py'),('safetensors','__init__.py')]: files.add(site/package/name)
    sources={str(p):sha(p) for p in sorted(files)}
    require(sources[str(HERE.parent/'fused_softmax.py')]=='77563689e63bc9b8f57eddf8431ab77989105e0bed64b86c0d83c929a008d9d2'
            and sources[str(HERE.parent/'softmax_backward.cu')]=='b9428c57aa7bb403f248a1fe627c36d30db13485e8d0f56bf60c9a74fe4b107e', 'Current original softmax/source pins differ')
    libraries=[dict(path=str(HERE/'e2b_softmax_resource_native_resume_20261008.so'),sha256='9e202d32d421eae282b296404b6c2899bbf1935a88d3a4b8affa702f2f1d210e'),
        dict(path=str(ROOT/'benchmarks/results/training_perf/e2b-softmax-resource-head-interleave-resume-20261008-compile-v1/e2b_softmax_resource_head_interleave_resume_20261008.so'),sha256='6c5ef892cf13a2159a3aaeb71b586a635168ac86ab6a0037b28e6a096568d09c')]
    for link in libraries: sources[link['path']]=link['sha256']
    proof['native_library_pins_reused_from_current_qualified_composition_no_binary_rehash_during_pair']=libraries
    proof['CPU']=dict(affinity=sorted(os.sched_getaffinity(0)),math_threads=1,seconds=time.monotonic()-began,
                      peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,AS_cap_bytes=128*2**20)
    write(PROOF,proof); sources[str(PROOF)]=sha(PROOF)
    prep=dict(schema='e2b_global_triangular_QK_preparation_v1',default_off=True,dispatch_allowed=False,
        hold_reason='Root admission after all6 controlled pair barrier; runtime operation-fixture qualification before GPU arithmetic',
        worker=str(WORKER),worker_sha256=sha(WORKER),kernel=str(KERNEL),kernel_sha256=sha(KERNEL),policy=POLICY,
        fixture=dict(path=str(FIXTURE),stat=[stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns],header_bytes=count,
            header_sha256=hashlib.sha256(header_raw).hexdigest(),header=header,query_stride=stride,
            metadata=dict(path=str(METADATA),sha256=sha(METADATA)),whole_payload_sha256_earned_at_runtime_before_GPU_arithmetic=True,
            historical_training_owner_source_gap_retained=True,current_training_gradient_provenance=False),
        native_library=libraries[0],forward_library=libraries[1],vendor_versions=vendors,
        resource=dict(physical_GPU=1,UUID=UUID,cpu_threads=1,math_threads=1,max_GPU_MiB=12288,max_RAM_GiB=16,
            worker_seconds=150,queue_seconds=180,max_retained_bytes=6*2**30),
        numerical_domain='All8 actual lower+diagonal QK coordinates; original full raw-QK F64 RMS and original strict budgets. Future zeros separately verified.',
        cost_decision='Fresh all8 streamed full QK F64 references only for promising timing; stop first candidate strict failure, retain earned references. Timing includes full output allocation and upper stores. Derive/pin unchanged native represented dScore; no complete VJP or training promotion.',
        source_sha256=sources)
    admitted=copy.deepcopy(prep);admitted.update(default_off=False,dispatch_allowed=True,hold_reason=None,
        root_source_admission=dict(path='/source-proof/root-review.json',sha256='0'*64));admitted['source_sha256']['/source-proof/root-review.json']='0'*64
    contract(prep,admitted)
    for field,value in [('policy',{}),('resource',{}),('fixture',{})]:
        bad=copy.deepcopy(admitted);bad[field]=value
        try:contract(prep,bad)
        except ValueError:pass
        else:raise ValueError('Changed protected '+field+' admitted')
    write(PREP,prep)
    manifest=dict(label='e2b_global_triangular_QK_retained_operation_resume_20261008_gpu1_v1',gpus=[1],kind='diagnostic',
        command=[str(ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--run','--plan',str(AP),'--output','{output}'],
        cpu_threads=1,worker_threads=1,max_gpu_memory_mib={'1':12288},max_ram_gib=16,timeout_seconds=180,
        diagnostic_timing=True,decision=prep['cost_decision'],default_off=True,dispatch_allowed=False,hold_reason=prep['hold_reason'],
        environment={},source_sha256={**sources,str(PREP):sha(PREP)})
    write(MF,manifest)
    require(not any(name in sys.modules for name in ('torch','numpy','triton','safetensors')), 'Source preparation imported a GPU/numerical framework')
    print(json.dumps(dict(preparation=dict(path=str(PREP),sha256=sha(PREP)),manifest=dict(path=str(MF),sha256=sha(MF)),
                          proof=dict(path=str(PROOF),sha256=sha(PROOF)),sources=len(sources),
                          prospective_archive_bytes=sum(Path(p).stat().st_size for p in sources),fixture_payload_bytes_read=0,
                          CPU_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    if args.prepare: prepare()
    else: print('{"dispatch_allowed":false,"GPU_framework_calls":0,"fixture_payload_bytes_read":0}')
