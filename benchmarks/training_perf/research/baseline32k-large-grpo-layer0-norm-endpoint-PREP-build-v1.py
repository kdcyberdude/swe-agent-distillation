"""Held tiny endpoint input/source/policy; no model read or resource authority."""
from pathlib import Path

worker=__import__('baseline32k-large-grpo-layer0-norm-endpoint-worker-v1')
HERE,ROOT,PREFIX=worker.HERE,worker.ROOT,worker.PREFIX
SOURCE_NAMES=('operation','worker','controller','root','PREP-build','CPUproof')
FIXTURE=HERE/'baseline32k-large-grpo-layer0-norm-CPUfixture-v1.json'
def build(*,include_proof=True):
    original=worker.read(HERE/'baseline32k-large-grpo-cycle-cost-screen-PREP-v13.json')
    fixture=worker.read(FIXTURE)
    worker.require(worker.sha(FIXTURE)=='6c1664cb637bea3479b04742c47230e136177e3c825035f15b2196e2c566c514'
        and fixture['input_shape']==[1,5376] and fixture['input_prediction_position']==1609
        and fixture['input_token_id']==107 and fixture['dtype']=='BF16','Original calibrated row/directscale')
    files=[HERE/(PREFIX+name+'-v1.py') for name in SOURCE_NAMES]
    files+=[FIXTURE,HERE/'baseline32k-large-grpo-layer0-norm-CPUreference-v1.py',
        HERE/'baseline32k-large-grpo-layer0-norm-CPUreference-v1.json',
        HERE/'baseline32k-large-grpo-cycle-cost-screen-readout-v13.json',
        HERE/'baseline32k-large-grpo-embedding-row-CPUreference-v1.json',
        HERE/'baseline32k-large-attention-fused-op-numerical-worker-v1.py',
        HERE/'baseline32k-large-attention-fused-op-numerical-controller-v1.py',
        HERE/'baseline32k-large-sft-sustained-worker-v1.py',HERE/'baseline32k-SFT600-observer-v1.py',
        HERE.parent/'gpu_queue.py',HERE/'pm_sft_pcie_controller_v1.py',
        worker.operation.IR,worker.operation.HF,
        worker.operation.SITE/'vllm/__init__.py',worker.operation.SITE/'vllm/_custom_ops.py',
        worker.operation.SITE/'vllm/model_executor/layers/layernorm.py',
        worker.operation.SITE/'torch/__init__.py',worker.operation.SITE/'torch/cuda/__init__.py']
    if include_proof:files.append(HERE/(PREFIX+'CPUproof-v1.json'))
    plan=dict(schema='baseline32k_large_grpo_layer0_norm_endpoint_PREP_v1',default_off=True,dispatch_allowed=False,
        job_label='baseline32k-large-grpo-layer0-norm-endpoint-reference-v1',reserved_gpus=list(range(6)),
        active_compute_physical_gpu=1,physical6_excluded=True,GPU_UUIDs=original['GPU_UUIDs'],
        execution=worker.EXECUTION,policy=worker.operation.POLICY,timeout_seconds=45,
        fixture=dict(path=str(FIXTURE),sha256=worker.sha(FIXTURE)),
        source_sha256={str(path.resolve()):worker.sha(path) for path in files},
        decision='Determine current C vs nativeIR/stockHF normalization rounding on an identical retained row/directscale before a matrix or wholemodel probe.',
        cost_basis='No model read/constructor: one5376-element retained BF16 row+directscale; native compiled body operands remain unknown.',
        no_model_or_rollout_reads=True,wholemodel_q_cause_proved=False,derivative_qualified=False,
        numerical_qualified=False,training_quality_qualified=False,MFU=None)
    worker.validate_plan(plan,dict(plan,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True)))
    return plan
if __name__=='__main__':
    worker.write(worker.PREP,build());print(worker.native.json.dumps(dict(path=str(worker.PREP),sha256=worker.sha(worker.PREP))))
