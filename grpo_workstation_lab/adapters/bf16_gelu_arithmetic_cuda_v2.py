"""One actual fused/native BF16 MLP activation comparison without model weights."""

import json
import os
import torch
import torch.nn.functional as F
import full_attention32k_cuda_v8 as controls

IDENT = 'BF16GELUARITHMETIC_GPU2'
O = controls.R/'grpo_workstation_lab/experiments'/IDENT
controls.IDENT,controls.O,controls.UNIT = IDENT,O,'grpo-lab-bf16geluarithmetic_gpu2.service'


def run():
    controls.gate()
    import vllm._custom_ops
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = controls.verify_rank_gpu(rank)
    metadata = {'rank':rank,**identity,'worker_pid':os.getpid(),
        'worker_start_ticks':int(controls.Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        'invocation_id':os.environ['INVOCATION_ID'],'no_model_weights':True,'optimizer_steps':0}
    controls.create(f'rank_{rank}_started.json',metadata)
    try:
        torch.manual_seed(17+rank)
        gate = torch.randn(1024,21504,device='cuda',dtype=torch.bfloat16)
        up = torch.randn_like(gate)
        native = F.gelu(gate,approximate='tanh')*up
        fused = torch.empty_like(native)
        torch.ops._C.gelu_tanh_and_mul(fused,torch.cat([gate,up],dim=-1))
        single_round = (F.gelu(gate.float(),approximate='tanh')*up.float()).to(torch.bfloat16)
        comparisons = []
        for name,left,right in [('fused_vs_native',fused,native),('fused_vs_FP32_single_round',fused,single_round)]:
            diff = (left.float()-right.float()).abs()
            comparisons.append({'case':name,'changed_values':int(torch.count_nonzero(diff)),
                'total_values':diff.numel(),'mean_abs':diff.mean().item(),'max_abs':diff.max().item()})
        controls.create(f'rank_{rank}_result.json',{**metadata,'status':'BF16_activation_arithmetic_comparison_complete',
            'comparisons':comparisons,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'scope':'Synthetic activation inputs only; does not establish fullmodel actor/learner parity or a repair.'})
    except Exception:
        controls.create(f'rank_{rank}_failure.json',{**metadata,'error':controls.traceback.format_exc(limit=40)})
        raise


if __name__ == '__main__':
    run()
