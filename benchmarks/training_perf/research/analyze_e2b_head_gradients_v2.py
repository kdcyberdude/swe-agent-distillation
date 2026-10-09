"""CPU retained-head proof: rounding floor and near-certain-target cancellation."""
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import torch
from safetensors import safe_open
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent))
from contraction_accuracy_probe import rounded_bf16


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and set(os.sched_getaffinity(0))=={28,29}
    torch.set_num_threads(2)
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_actual_native_head_numerical_v2'
    report=json.loads((job/'worker/head-numerical.json').read_text());proof_path=job/'worker/head-proof.safetensors'
    assert sha(proof_path)==report['proof_sha256'];proof=load_file(proof_path,device='cpu')
    reference=proof['reference_FP64_hidden_VJP'];lp64=proof['reference_FP64_selected_logprobs'];hidden=proof['represented_hidden'].double()
    incoming=proof['incoming_logprob_gradient'];targets=proof['selected_token_ids'];rows=[]
    baseline=rounded_bf16(reference).double();floor_rmse=(baseline-reference).square().mean(-1).sqrt()
    candidate=proof['candidate_FP32_M32_hidden_VJP'].double();lp32=proof['candidate_FP32_M32_selected_logprobs']
    checkpoints=ROOT/'models/gemma-4-E2B-it/model.safetensors'
    # Only selected target rows are read, never the full model/head tensor.
    with safe_open(checkpoints,framework='pt',device='cpu') as base:
        head=base.get_slice('model.language_model.embed_tokens.weight')
        for index in report['variants']['candidate_FP32_M32']['hidden_VJP']['violating_rows']:
            weight=head[int(targets[index]):int(targets[index])+1].squeeze(0).double()
            raw=math.fsum((hidden[index]*weight).tolist());derivative=1-math.tanh(raw/30)**2
            missing_probability=-math.expm1(float(lp64[index]))
            subtractive32=float(1-torch.exp(lp32[index]))
            missing=incoming[index]*(subtractive32-missing_probability)*derivative*weight
            actual=candidate[index]-reference[index]
            cosine=float((missing@actual)/(missing.norm()*actual.norm())) if missing.norm() and actual.norm() else None
            residual=(actual-missing).square().mean().sqrt()
            rms=reference[index].square().mean().sqrt();rmse=actual.square().mean().sqrt()
            rows.append({'row':index,'target_token_id':int(targets[index]),'reference_selected_logprob_FP64':float(lp64[index]),
                'candidate_selected_logprob_FP32':float(lp32[index]),'accurate_one_minus_target_probability':missing_probability,
                'FP32_one_minus_exp_selected_logprob':subtractive32,'reference_hidden_VJP_RMS':float(rms),
                'candidate_hidden_VJP_RMSE':float(rmse),'relative_row_RMSE':float(rmse/rms),
                'BF16_rounding_floor_RMSE':float(floor_rmse[index]),'rounding_floor_relative_row_RMSE':float(floor_rmse[index]/rms),
                'predeclared_bound':report['variants']['candidate_FP32_M32']['hidden_VJP']['per_row_bound'][index],
                'predicted_FP32_target_residual_error_RMSE':float(missing.square().mean().sqrt()),
                'observed_error_cosine_to_target_residual_rounding':cosine,'error_after_target_residual_correction_RMSE':float(residual),
                'target_raw_dot_CPU_fsum':raw,'target_softcap_derivative_FP64':derivative})
    result={'kind':'e2b_retained_head_tiny_gradient_analysis_v2','original_status':report['status'],'prespecified_failures_preserved':True,'explanatory_correction_from_v1':'Use actual FP32 residual minus FP64 residual, including FP32 overshoot; original native/component results and failures unchanged',
        'rows':rows,'candidate_global_relative_L2':report['variants']['candidate_FP32_M32']['hidden_VJP']['relative_L2'],
        'BF16_floor_global_relative_L2':float((baseline-reference).norm()/reference.norm()),
        'interpretation':'Tiny row errors can be compared with FP32 log-softmax target derivative cancellation and the independent correctly-rounded BF16 floor. A proposed stable backward computes target residual as sum of non-target probabilities; original operation gates remain failed/held until an independently qualified new probe.',
        'scope':'Same retained FP64 proof and represented BF16 inputs, selected target head rows only; no model forward, CUDA context, new gate or quality claim',
        'source_sha256':{str(p):sha(p) for p in [Path(__file__),HERE.parent/'contraction_accuracy_probe.py',proof_path,job/'worker/head-numerical.json']},
        'checkpoint_operand_source':'Frozen base tied model.language_model.embed_tokens.weight selected rows; original checkpoint stat/header source pinned by head plan',
        'max_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'CPU_affinity':[28,29],'CUDA_initialized':torch.cuda.is_initialized()}
    with (job/'head-tiny-gradient-analysis-v2.json').open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
