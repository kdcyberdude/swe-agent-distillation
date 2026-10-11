"""CPU-only useful learner geometry for already closed original update reports.

Caller supplies an admitted group, completed update and arithmetic ledger in RAM.
No training, framework imports, density files or model payloads are accessed.
Counts a loss forward/backward once; audits and every checkpoint replay excluded.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
GEOMETRY=HERE/'baseline32k-small-grpo-cycle-flops-source-readout-v1.json'
GEOMETRY_SHA='406174916566b25cd86d0297d5fe8aae177d8c4e3667e70073a1c2cf60ffdd7f'


def require(ok,message):
    if not ok:
        raise ValueError(message)


def geometry():
    raw=GEOMETRY.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==GEOMETRY_SHA,'Earned structural geometry differs')
    value=json.loads(raw)['shape_report']
    require(len(value['layers'])==35 and value['window']==512
            and value['LoRA_rank']==32 and value['LoRA_projection_count']==50,
            'Original35q/15v shared-KV geometry required')
    return value


def segment_work(tokens,actions):
    require(type(tokens) is int and type(actions) is int and 1<tokens<=32768
            and 0<actions<tokens,'Original combined-cap token/action counts required')
    shape=geometry();h,heads,rank,ple,vocab=1536,8,32,256,262144
    frozen=shape['PLE_input_projection_flops_per_query']*tokens
    lora=attention=parameters=0
    for row in shape['layers']:
        index,dim,shared=row['index'],row['head_dim'],row['shared_KV']
        q,v=heads*dim,dim
        # Frozen layer0 Q/K/V inputs are raw frozen embeddings: no input VJP.
        frozen+=2*tokens*h*((3*q+2*v) if index==0 else 2*(2*q+(0 if shared else 2*v)))
        frozen+=2*tokens*(row['MLP_flops_per_query']+row['PLE_layer_flops_per_query'])
        for outputs in ([q] if shared else [q,v]):
            lora+=2*tokens*h*rank*(2 if index==0 else 3)+6*tokens*rank*outputs
            parameters+=rank*(h+outputs)
        window=min(tokens,512) if row['kind']=='sliding_attention' else tokens
        pairs=window*(window+1)//2+(tokens-window)*window
        # First frozen K has no gradient; Q and V have LoRA gradients.
        attention+=(10 if index==0 else 12)*heads*dim*pairs
    require(parameters==5357568,'Original trainable parameter count differs')
    head=4*actions*vocab*h
    return dict(tokens=tokens,action_tokens=actions,
        frozen_base_forward_input_VJP_flops=frozen,
        LoRA_forward_input_weight_VJP_flops=lora,
        selected_head_forward_input_VJP_flops=head,
        causal_window_attention_forward_backward_flops=attention,
        useful_loss_forward_backward_matrix_flops=frozen+lora+head+attention,
        trainable_LoRA_parameters=parameters,
        scope='Dense BF16-equivalent mathematical work, not instruction counting. FP32 head input VJP and compact FP32 attention retain their actual precision; no frozen-weight VJPs, checkpoint replay, padding, softmax, norms or Adam.')


def learner_report(document,update,arithmetic,*,group_sha256):
    """Missing complete execution coverage yields unknown, never a fabricated gain."""
    try:
        require(arithmetic.get('completed') is True and arithmetic.get('phase')=='update'
                and update.get('fresh_process') is True,'Closed update/arithmetic ledger required')
        steps=update.get('optimizer_steps');audit=update.get('audit',{})
        require(type(steps) is int and steps in (0,1)
                and audit.get('prepared_group_sha256')==group_sha256,
                'Original closed group/optimizer-step identity required')
        rollouts=document['rollouts']
        require(len(rollouts)==6 and len({r['rollout_id'] for r in rollouts})==6
                and len({r['task_id'] for r in rollouts})==1,
                'Original single-task fresh K6 group required')
        rewards=[r['reward'] for r in rollouts]
        require(all(type(v) in (int,float) and v in (0,1) for v in rewards)
                and all(r['reward_source'].startswith('grader:') for r in rollouts),
                'Real original binary grader rewards required')
        mean=sum(rewards)/6;std=math.sqrt(sum((v-mean)**2 for v in rewards)/6)
        advantages={(r['task_id'],r['rollout_id']):(r['reward']-mean)/std if std else 0.
                    for r in rollouts}
        expected={}
        for rollout in rollouts:
            require(rollout['segments'],'Original nonempty acting segments required')
            for index,segment in enumerate(rollout['segments']):
                mask=segment['action_mask'];tokens=len(segment['input_ids'])
                require(tokens==len(mask)==len(segment['old_logprobs'])
                        and all(type(v) is bool for v in mask) and not mask[0],
                        'Original represented action-mask alignment required')
                actions=sum(mask);work=segment_work(tokens,actions)
                expected[(rollout['task_id'],rollout['rollout_id'],index)]=(actions,work)
        require(audit.get('acting_calls')==len(expected)
                and audit.get('action_tokens')==sum(v[0] for v in expected.values()),
                'Closed audit does not cover the complete original group')
        loss=audit.get('actual_loss_diagnostics',{})
        if steps==0:
            require(update.get('zero_variance_group') is True and not std
                    and loss.get('status')=='zero_variance_skip_no_backward',
                    'Explicit original all-zero-advantage skip required')
            return dict(status='closed_zero_variance_skip',genuine_updates=0,
                useful_learner_loss_matrix_flops=0,loss_forward_backward_calls=0,
                audit_forward_calls=len(expected),
                audit_and_training_seconds=update.get('audit_and_training_seconds'),
                learner_wall_seconds=update.get('learner_wall_seconds'),whole_cycle_MFU_pct=None,
                qualified_complete_cycle=False,
                scope='Audit/model load/export/restore costs remain in elapsed time; skip is not a genuine learner update.')
        require(update.get('zero_variance_group') is False and std>0
                and update.get('real_calls')==update.get('physical_calls')==len(expected)
                and 0<update.get('replicated_DDP_grad_norm_before_clip',0)<math.inf
                and loss.get('status')=='actual_objective_inputs_verified',
                'Original genuine one-step execution coverage required')
        rows=loss['per_call'];seen=set();useful=[]
        for row in rows:
            key=(row['task_id'],row['rollout_id'],row['call_index'])
            require(key in expected and key not in seen,'Missing/repeated actual loss call')
            seen.add(key);advantage=advantages[key[:2]];actions,work=expected[key]
            require(row['action_tokens']==actions and row['advantage']==advantage,
                    'Actual loss mask/advantage differs from original group')
            if advantage!=0:
                useful.append(dict(task_id=key[0],rollout_id=key[1],call_index=key[2],**work))
        require(seen==set(expected) and loss['active_gradient_contribution_actions']>0,
                'Incomplete or entirely clipped genuine learner update')
        return dict(status='closed_genuine_update_work_counted',genuine_updates=1,
            useful_learner_loss_matrix_flops=sum(r['useful_loss_forward_backward_matrix_flops'] for r in useful),
            loss_forward_backward_calls=len(useful),audit_forward_calls=len(expected),
            calls=useful,group_sha256=group_sha256,
            audit_and_training_seconds=update.get('audit_and_training_seconds'),
            learner_wall_seconds=update.get('learner_wall_seconds'),whole_cycle_MFU_pct=None,
            qualified_complete_cycle=False,
            scope='Only original genuine loss forward/backward counted once. Complete-cycle inference, compactor and elapsed-time joins remain required.',
            excludes=['audit/validation forwards','restore forwards','checkpoint replay',
                'zero-advantage or padding calls','frozen weight VJPs','sampling','softmax/norms','optimizer'])
    except (ValueError,KeyError,TypeError,IndexError) as error:
        return dict(status='unknown_execution_coverage',reason=str(error),genuine_updates=None,
            useful_learner_loss_matrix_flops=None,whole_cycle_MFU_pct=None,qualified_complete_cycle=False)


def math_sanity():
    a=segment_work(32,1);b=segment_work(32,2)
    require(b['useful_loss_forward_backward_matrix_flops']-a['useful_loss_forward_backward_matrix_flops']
            ==4*262144*1536,'Only requested selected-head rows should vary with action count')
    require(segment_work(512,1)['trainable_LoRA_parameters']==5357568,
            'Fixed original50-projection LoRA geometry required')
    require(learner_report({}, {}, {}, group_sha256='0'*64)['useful_learner_loss_matrix_flops'] is None,
            'Missing execution coverage must remain unknown')
    return dict(passed=True,targeted_math_only=True,GPU_calls=0,framework_imports=0,
        model_payload_reads=0,actual_update_results=0,example_work=segment_work(32768,512))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--math-sanity',action='store_true')
    args=parser.parse_args()
    print(json.dumps(math_sanity() if args.math_sanity else
        dict(default_off=True,GPU_calls=0,framework_imports=0),indent=2,allow_nan=False))
