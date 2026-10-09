"""Seal held windowed F64 original-fixture operation and independent readout; no dispatch."""
import copy
import hashlib
import json
from pathlib import Path
import e2b_query_tiled_attention_windowed_fp64_operation_resume_20261008 as w

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
STEM='e2b-query-tiled-attention-windowed-fp64-resume-20261008-'
CSTEM='e2b-query-tiled-attention-windowed-fp64-readout-resume-20261008-'
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def link(path):return {'path':str(path),'sha256':sha(path)}
def write(path,value):
    if path.exists():assert read(path)==value,'Retained packet differs';return
    with path.open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

operation=Path(w.__file__).resolve();kernel=w.KERNEL
reader=HERE/'e2b_query_tiled_attention_windowed_fp64_readout_resume_20261008.py'
proof_names=[('e2b_query_tiled_attention_windowed_fp64_CPU_proof_resume_20261008.py',STEM+'CPU-proof-v1.json',71),
 ('e2b_query_tiled_attention_windowed_fp64_readout_CPU_proof_resume_20261008.py',CSTEM+'CPU-proof-v1.json',57),
 ('e2b_query_tiled_attention_windowed_fp64_admission_CPU_proof_resume_20261008.py',
  'e2b-query-tiled-attention-windowed-fp64-admission-resume-20261008-CPU-proof-v1.json',17)]
proofs=[]
for code,name,count in proof_names:
    source=HERE/code;proof=HERE/name;p=read(proof)
    assert p['status']=='PASS' and p['checks_count']==count and p['worker_sha256']==sha(operation)
    assert p['reader_sha256']==sha(reader) and p['proof_source_sha256']==sha(source)
    proofs.append((source,proof))
assert read(proofs[0][1])['kernel_sha256']==sha(kernel)
generated=HERE/(STEM+'generated-operation-source-v1.txt');body=w.source()+'\n'
if generated.exists():assert generated.read_text()==body
else:generated.write_text(body)
assert hashlib.sha256(body[:-1].encode()).hexdigest()==read(proofs[0][1])['source_generated_run_sha256']
qualified=HERE/'e2b-query-tiled-attention-fp64-readout-resume-20261008-result-v1.json'
assert sha(qualified)=='99f5c2929a783a111fdd11b9f667ec508556234f0da9b0e63d12bbd78a4c900f'
assert read(qualified)['all_original_generated_operation_accuracy_gates_pass'] is True
oldp=HERE/'e2b-query-tiled-attention-fp64-resume-20261008-preparation-v1.json'
oldc=HERE/'e2b-query-tiled-attention-fp64-readout-resume-20261008-preparation-v1.json'
original=read(oldp)
contract=HERE/(STEM+'source-contract-v1.json')
write(contract,{'schema':'e2b_windowed_fp64_source_contract_v1','prior_full_key_F64_kernel':link(w.previous.KERNEL),
 'new_kernel':link(kernel),'prior_operation':link(w.previous.__file__),'generated_operation_source':link(generated),
 'qualified_full_key_F64_original_case_readout':link(qualified),
 'tile_F64_QK_softmax_AV_arithmetic_AST_unchanged':True,
 'operation_changes':'Exactly five executable/source/schema/arm/output routes; represented stored BF16 inputs/incoming/masks, full Y/gQ/gK/gV coverage, original110/120s resource envelope and no new references unchanged.',
 'kernel_changes':['Validate only original local512/D256 or global/D512 geometry and the entire supplied constant BF16 causal/window mask.',
  'Cache at most two live mask identities plus version/shape/stride/offset/window after complete validation; mutation or different tensor forces validation.',
  'Check finite represented Q/K maximum magnitude<=65536 and finite V on every complete invocation.',
  'Local query[start:stop] crops only K/V[max(0,start-511):stop]; slice the supplied mask to exactly that range. Global full key set unchanged.',
  'Retain one F64 Q/K/V cast and shared GQA expansion outside all query512 nonreentrant checkpoints; same F64 tile arithmetic and original BF16 output/leaf boundaries.',
  'Add complete ranges/full-mask/domain/cost witnesses to each original attention ledger row.'],
 'exact_zero_domain':{'QK_magnitude_max':65536.,'D_max':512,'conservative_dot_abs_bound':2*512*65536.**2,
  'BF16_minimum':-3.3895313892515355e38,'masked_minus_rowmax_bound':-3.3895313892515355e38+4*512*65536.**2,
  'F64_exp_exact_zero_at_or_below':-800.,'all_rows_have_unmasked_diagonal':True,
  'proof':'Each represented BF16 product is bounded by2^32; generous doubled D-product sum bounds F64 dot rounding. The minimum finite BF16 additive mask plus2*dot_bound remains far below-800. Full canonical-mask validation proves all removed keys masked and each row has an allowed diagonal. Thus removed softmax weights and their ideal derivatives are exactly zero; summation/GEMM association may still change finite rounding and requires unchanged operation accuracy gates.'},
 'mask_validation_cost':'Complete T*T mask read/comparison per distinct live version in query512 blocks, at most two cached identities; each layer/replay performs a Q/K maximum and V-finite reduction with synchronization. These are included in measured worker time, never charged as free.',
 'readout_changes':'Original source/archive/resource/header checks with new executable/schema/output routes; same represented inputs and full strict metric functions; require exact actual range and mask/domain witness matching stored represented Q/K/V.',
 'repeatability_is_separate_from_accuracy':True,'original8192_learner_guard_unchanged':True,
 'actual_model13187_numerical_or_genuine_GRPO_update_or_quality_qualified':False,'automatic_promotion':False})
files=[operation,kernel,reader,Path(__file__),generated,contract,oldp,oldc,qualified,Path(w.previous.__file__),
       Path(w.previous.KERNEL),Path(HERE/'e2b_query_tiled_attention_fp64_readout_resume_20261008.py')]
for source,proof in proofs:files.extend((source,proof))
sources={**original['source_sha256'],**{str(p):sha(p) for p in files}}
prep=copy.deepcopy(original)
prep.update(schema='e2b_query_tiled_attention_windowed_fp64_preparation_v1',worker=str(operation),worker_sha256=sha(operation),
 kernel=str(kernel),kernel_sha256=sha(kernel),source_sha256=sources,prospective_reader=link(reader),
 CPU_source_semantic_admission_proof=link(proofs[0][1]),CPU_complete_case_reader_proof=link(proofs[1][1]),
 CPU_archive_resource_admission_proof=link(proofs[2][1]),source_contract=link(contract),
 qualified_original_full_key_F64_control=link(qualified),
 candidate_arithmetic='Local512 removes only proved exact-zero masked keys, globalfull unchanged; complete F64 tile arithmetic and shared outer accumulation to original BF16 output/leaves.',
 decision='Do both windowed F64 arms pass every unchanged original coordinate/row/exactzero gate on all four retained BF16 fixtures/references, with complete mask/domain/key-range witnesses? This operation must pass before any fullmodel13187 memory dispatch.',
 cost_estimate='Same four retained generated cases/two arms/no new references. Local key unions<=1023, global fullkeys<=1025. Added mask checks/domain reductions are included. Original110s worker/120s queue,3.5GiB allocator/4GiB added GPU/16GiB host/oneCPU retained.',
 dispatch_allowed=False,default_off=True,hold_reason='Root source/live-owner/lease/resource admission; no outputs read before prospective reader freezes.',
 controlled_performance_or_actual13187_numerical_or_GRPO_update_or_quality_admitted=False,automatic_promotion=False)
pfile=HERE/(STEM+'preparation-v1.json');write(pfile,prep)
manifest={'label':'e2b_query_tiled_attention_windowed_fp64_resume_20261008_gpu1_v2','kind':'diagnostic','diagnostic_timing':True,
 'dispatch_allowed':False,'default_off':True,'hold_reason':prep['hold_reason'],'decision':prep['decision'],
 'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(operation),'--run','--plan',str(HERE/(STEM+'admitted-plan-v2.json')),'--output','{output}'],
 'gpus':[1],'cpu_threads':1,'worker_threads':1,'max_ram_gib':16,'timeout_seconds':120,
 'max_gpu_memory_mib':{'1':4096},'environment':{},'source_sha256':{**sources,str(pfile):sha(pfile)}}
mfile=HERE/(STEM+'manifest-preparation-v1.json');write(mfile,manifest)
cpu=copy.deepcopy(read(oldc));cpu.update(schema='e2b_query_tiled_attention_windowed_fp64_CPU_preparation_v1',
 reader=str(reader),reader_sha256=sha(reader),source_sha256={**sources,str(pfile):sha(pfile)},expected_job_label=manifest['label'],
 CPU_source_semantic_admission_proof=link(proofs[0][1]),CPU_complete_case_reader_proof=link(proofs[1][1]),
 CPU_archive_resource_admission_proof=link(proofs[2][1]),source_contract=link(contract),operation=None,
 qualified_original_full_key_F64_control=link(qualified),
 command=[str(ROOT/'benchmarks/.venv/bin/python'),str(reader),'--run','--plan',str(HERE/(CSTEM+'admitted-plan-v2.json')),
 '--output',str(HERE/(CSTEM+'result-v1.json'))])
cfile=HERE/(CSTEM+'preparation-v1.json');write(cfile,cpu)
print(json.dumps({'status':'FROZEN_HELD','worker':link(operation),'kernel':link(kernel),'reader':link(reader),
 'GPUpreparation':link(pfile),'manifest':link(mfile),'CPUpreparation':link(cfile),'source_contract':link(contract),
 'CPUproofs':[link(p) for _,p in proofs],'sourcepins':len(sources)},indent=2))
