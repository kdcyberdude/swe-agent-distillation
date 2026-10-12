"""CPU metadata fixture and exact measurement-only inverse to frozen worker4."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

H=Path(__file__).resolve().parent
WORKER=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v5.py'
PROOF=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-CPUproof-v5.json'
PREP=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v5.json'
OLD=H/'baseline32k-unsloth-E2B-GRPO32K-sharded-worker-v4.py'

def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def guard_source(text):
    node=next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name=='activation_guard')
    return '\n'.join(text.splitlines()[node.lineno-1:node.end_lineno])

class Tensor:
    def __init__(self,device='cpu',shape=(2,3),floating=True):
        self.device=SimpleNamespace(type=device);self.shape=shape;self.dtype='torch.float32';self.layout='torch.strided'
        self.requires_grad=False;self.floating=floating;self.detaches=0
    def numel(self):
        n=1
        for size in self.shape:n*=size
        return n
    def element_size(self):return 4
    def stride(self):return (3,1) if len(self.shape)==2 else ()
    def is_floating_point(self):return self.floating
    def detach(self):self.detaches+=1;return self

def main():
    began=time.monotonic();assert os.sched_getaffinity(0)=={44} and not PROOF.exists() and not PREP.exists()
    prior=json.loads((H/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v4.json').read_text())
    for path,digest in prior['source_sha256'].items():assert ref(Path(path))['sha256']==digest,path
    assert ref(OLD)['sha256']=='bdf00d4477557d3d800c8b391dc9b13fca65ef56358480070095548bba558d5c'
    before=OLD.read_text();after=WORKER.read_text();oldguard=guard_source(before);newguard=guard_source(after)
    inverse=after.replace(newguard,oldguard).replace('BASELINE32K_UNSLOTH_E2B_SHARDED_V5_ROOT_ALLOWED','BASELINE32K_UNSLOTH_E2B_SHARDED_V4_ROOT_ALLOWED').replace('baseline32k_unsloth_E2B_GRPO32K_sharded_actual_v5','baseline32k_unsloth_E2B_GRPO32K_sharded_actual_v4')
    assert inverse==before
    worker=load(WORKER,'_metadata_worker5');oldworker=load(OLD,'_frozen_worker4')
    assert worker.program((H/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes())==oldworker.program((H/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes())
    assert 'extract_stack(limit=17)[:-1]' in newguard and 'locals' not in newguard
    for node in ast.walk(ast.parse(newguard)):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
            assert node.func.attr not in ('cpu','cuda','to','numpy','item','tolist','untyped_storage','storage')
    fake=SimpleNamespace(autograd=SimpleNamespace(graph=SimpleNamespace(saved_tensors_hooks=lambda p,u:SimpleNamespace(pack=p,unpack=u))))
    result={'saved_tensor_devices':{}};hooks=worker.activation_guard(fake,result)
    cuda=Tensor('cuda');assert hooks.pack(cuda) is cuda and cuda.detaches==1 and 'rejected_saved_tensor_metadata' not in result
    empty=Tensor(shape=(0,3));integer=Tensor(floating=False)
    assert hooks.pack(empty) is empty and hooks.pack(integer) is integer and 'rejected_saved_tensor_metadata' not in result
    def invoke(depth,value):
        if depth:return invoke(depth-1,value)
        return hooks.pack(value)
    rejected=Tensor()
    try:invoke(25,rejected);raise RuntimeError('Nonempty CPU float admitted')
    except AssertionError as exc:assert str(exc)=='Nonempty floating activation saved onCPU'
    metadata=copy.deepcopy(result['rejected_saved_tensor_metadata'])
    assert metadata['shape']==[2,3] and metadata['stride']==[3,1] and metadata['dtype']=='torch.float32'
    assert metadata['numel']==6 and metadata['nbytes']==24 and metadata['requires_grad'] is False and metadata['layout']=='torch.strided'
    assert len(metadata['caller_stack'])==16 and rejected.detaches==0
    assert all(set(row)=={'filename','lineno','function'} for row in metadata['caller_stack'])
    try:hooks.pack(Tensor(shape=()));raise RuntimeError('CPU scalar admitted')
    except AssertionError:pass
    assert result['rejected_saved_tensor_metadata']==metadata
    assert hooks.unpack(cuda) is cuda
    fallback={'saved_tensor_devices':{}};fallback_hooks=worker.activation_guard(fake,fallback);sparse=Tensor()
    sparse.stride=lambda:(_ for _ in ()).throw(RuntimeError('stride unsupported'))
    try:fallback_hooks.pack(sparse);raise RuntimeError('Unsupported stride bypassed reject')
    except AssertionError:pass
    assert fallback['rejected_saved_tensor_metadata']['stride'] is None
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    proof=dict(passed=True,worker=ref(WORKER),protected_worker4=ref(OLD),exact_whole_source_inverse=True,
        namespace_deltas=['ROOT_ALLOWED V4->V5','actual receipt schema v4->v5'],activation_guard_before=oldguard,activation_guard_after=newguard,
        original_program_math_callbacks_placement_sampling_rewards_budgets_byte_identical=True,prior_source_pins_verified=len(prior['source_sha256']),
        metadata_before_same_strict_rejection=True,first_rejection_retained=True,CPU_scalar_still_rejected=True,empty_and_nonfloating_CPU_unchanged=True,
        CUDA_detach_and_unpack_unchanged=True,unsupported_stride_does_not_bypass_reject=True,logical_tensor_bytes_not_storage_residency=True,
        bounded16frames_no_values_locals_payload_copies=True,synthetic_metadata_fixture=metadata,
        actual_runtime_tensor_provenance_unknown=True,framework_GPU_model_tensor_DSO_Docker_calls=0,default_off=json.loads(default.stdout),seconds=time.monotonic()-began)
    PROOF.write_text(json.dumps(proof,indent=2)+'\n')
    prep=copy.deepcopy(prior);prep.update(schema='baseline32k_unsloth_E2B_GRPO32K_sharded_PREP_v5',worker=ref(WORKER),CPU_source_proof=ref(PROOF),
        status='MEASUREMENT_ONLY_CPU_SAVED_FLOAT_CLASSIFICATION_PREPARED_RUNTIME_HELD',protected_v4=ref(OLD),
        source_changes='Only capture first rejected saved nonCUDA float metadata plus <=16 Python caller frames before unchanged strict rejection; fresh root flag/schema/cache namespace. Exact whole-source inverse to frozenworker4. No arithmetic, sampling, schedule, residency, offload or observer behavior changes.',
        decision='Classify first AOT saved CPU float as scalar/metadata or activation from actual metadata/provenance; no performance claim or whitelist.',
        cheaper_evidence='Closedworker4 normal compiled head/logprob source has no explicit CPU allocation; root text export found no configured-cache Inductor .py. Tensor metadata missing, so diagnostic required if root admits.',
        retained_failure=ref(H/'baseline32k-unsloth-E2B-parallel-readout-v4.json'),metadata_collection=dict(first_rejected_tensor_only=True,max_caller_frames=16,tensor_values=False,tensor_copies=False,strict_rejection=True),
        exact_versions=dict(Unsloth='2026.10.3',UnslothZoo='2026.10.3',TRL='0.28.0',Transformers='5.8.0',PEFT='0.18.0',Accelerate='1.12.0',Torch='2.13.0+cu130',Triton='3.7.1',compressed_tensors='0.17.0',loguru='0.7.3',vLLM_installed=False))
    env=prep['runtime']['environment'];env.pop('BASELINE32K_UNSLOTH_E2B_SHARDED_V4_ROOT_ALLOWED');env['BASELINE32K_UNSLOTH_E2B_SHARDED_V5_ROOT_ALLOWED']='1'
    for key in ['HF_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR']:env[key]=env[key].replace('E2B-sharded-v4-cache','E2B-sharded-v5-cache')
    prep['source_sha256'].update({str(p):ref(p)['sha256'] for p in [WORKER,PROOF,Path(__file__).resolve(),OLD,H/'baseline32k-unsloth-E2B-GRPO32K-sharded-PREP-v4.json',H/'baseline32k-unsloth-E2B-parallel-readout-v4.json']})
    PREP.write_text(json.dumps(prep,indent=2)+'\n');print(json.dumps(dict(passed=True,worker=ref(WORKER),CPUproof=ref(PROOF),PREP=ref(PREP))))

if __name__=='__main__':main()
