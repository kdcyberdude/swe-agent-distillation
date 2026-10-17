"""Source-pinned GSPO adaptation of the existing native QAT rollout pipeline.

Fresh processes own these bindings. The retained GRPO worker and live imports
are never edited. Generation, reward, FSDP, rank32 adapters and AdamW stay fixed.
"""
import argparse
import ast
from contextlib import contextmanager
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys

import large_gspo_objective
import large_gspo_attention
import large_gspo_data
import large_gspo_resident
import large_gspo_actor_control
from large_gspo_profile import Profile

@contextmanager
def reuse_scope(plan, policy, native, audit):
    if not plan.get('reuse_mlp'):
        yield
        return
    path = Path(os.environ['RL_BASELINE_REPO_ROOT']) / 'benchmarks/training_perf/large_sft_projection_reuse.py'
    spec = importlib.util.spec_from_file_location('large_gspo_native_sibling_reuse', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with module.binding(policy, native, enabled=True) as stats:
        audit.setdefault('native_MLP_reuse', []).append(stats)
        yield


def render_worker(source):
    edits = [
        ("objective='GRPO', beta=0.,", "objective='GSPO', beta=0.,"),
        ("                  mfu_kind='architecture estimate; not hardware FLOP counters')\n",
         "                  mfu_kind='architecture estimate; not hardware FLOP counters',\n"
         "                  sequence_clip=[.0003, .0004], reward_contract=plan['reward'],\n"
         "                  instrumented=plan.get('profile', False),\n"
         "                  reduction='equal response; length-normalized sequence ratio')\n"),
        ('        restore_train_attention = qat_train_attention.install(torch,result,plan.get(\'qat_gpu_kv\',False),\n'
         '            plan.get(\'qat_bf16_attention\',False))\n',
         "        restore_train_attention = (None if plan['learner_attention'] != 'native'\n"
         "            else qat_train_attention.install(torch, result, True, True))\n"),
        ("        actor = factory.make_policy(base) if plan.get('qat_actor_inference') else None\n",
         "        actor = factory.make_policy(base) if plan.get('qat_actor_inference') else None\n"
         "        if plan['learner_attention'] != 'native':\n"
         "            restore_train_attention = _gspo_attention.install(torch, result, plan['learner_attention'])\n"
         "        result['phase'] = 'meta_model_and_numerical_gates_complete'\n"
         "        publish()\n"),
        ("        parameters = [p for p in policy.parameters() if p.requires_grad]\n",
         "        result['phase'] = 'checkpoint_materialized'\n"
         "        publish()\n"
         "        parameters = [p for p in policy.parameters() if p.requires_grad]\n"),
        ("        restore_concat = qat_concat.install(torch, policy, result)\n",
         "        restore_concat = None if plan.get('resident_learner') else qat_concat.install(torch, policy, result)\n"),
        ("        restore_k = qat_k_proj.install(torch,policy,result,output)\n",
         "        restore_k = None if plan.get('resident_learner') else qat_k_proj.install(torch,policy,result,output)\n"),
        ("        restore_rotary = qat_rotary.install(torch,policy,result)\n",
         "        restore_rotary = None if plan.get('resident_learner') else qat_rotary.install(torch,policy,result)\n"),
        ("        policy, _ = (qat_cpu_shards.initialize(torch,factory,policy,base) if plan.get('qat_cpu_shards')\n"
         "                     else factory.init_policy(policy, base))\n",
         "        if plan.get('resident_learner'):\n"
         "            policy, _ = _gspo_resident.initialize(torch, factory, policy, base, plan, result)\n"
         "        else:\n"
         "            policy, _ = (qat_cpu_shards.initialize(torch,factory,policy,base) if plan.get('qat_cpu_shards')\n"
         "                         else factory.init_policy(policy, base))\n"),
        ("            result['qat_FSDP_shard_placement']='CPUOffloadPolicy(pin_memory=False); GPU single-tensor AdamW mirrors'\n",
         "            result['qat_FSDP_shard_placement'] = ('GPU raw W4 shards; replicated LoRA; GPU single-tensor AdamW mirrors'\n"
         "                if plan.get('resident_learner') else 'CPUOffloadPolicy(pin_memory=False); GPU single-tensor AdamW mirrors')\n"),
        ("            references = qat_actor.k_references(policy)\n",
         "            references = (_gspo_actor_control.k_references(torch, policy, base) if plan.get('resident_learner')\n"
         "                else qat_actor.k_references(policy))\n"),
        ("            generation_cache_mode(True)\n",
         "            generation_cache_mode(True)\n"
         "            _gspo_resident.before_generation(plan, policy, torch, result)\n"),
        ("                native_states = policy(probe, generate=True)\n",
         "                native_states = (_gspo_actor_control.states(plan, torch, probe, decode=False, audit=result)\n"
         "                    if plan.get('resident_learner') else policy(probe, generate=True))\n"),
        ("                    native_decode = policy(probe[:,-1:],cache=native_states.past_key_values,generate=True)\n",
         "                    native_decode = (_gspo_actor_control.states(plan, torch, probe[:,-1:], decode=True, audit=result)\n"
         "                        if plan.get('resident_learner') else policy(probe[:,-1:],cache=native_states.past_key_values,generate=True))\n"),
        ("        result['gpu_uuid'] = str(torch.cuda.get_device_properties(0).uuid)\n",
         "        result['gpu_uuid'] = str(torch.cuda.get_device_properties(0).uuid)\n"
         "        result['gpu_sm'] = list(torch.cuda.get_device_capability(0))\n"),
        ('                    loss = original.clipped_grpo_loss(new, old, float(advantage), clip_epsilon=.2) / (GROUP * len(generated))\n',
         '                    loss = _gspo_objective.sequence_loss(new, old, advantage) / GROUP\n'
         "                    ratio = (new.detach() - old).mean().exp()\n"
         "                    result.setdefault('sequence_objective_inputs', []).append(dict(step=step+1,\n"
         "                        new_logprobs=new.detach().cpu().tolist(), behavior_logprobs=old.cpu().tolist(),\n"
         "                        advantage=float(advantage), sequence_ratio=float(ratio),\n"
         "                        loss=float(loss.detach()), response_tokens=len(generated)))\n"),
        ('            if step == 0:\n                dist.barrier()\n',
         "            if plan['mode'] == 'pilot':\n"
         "                publish()\n"
         "                if step + 1 >= plan['pilot_updates']:\n"
         "                    result['passed'] = True\n"
         "                    break\n"
         '            if step == 0:\n                dist.barrier()\n'),
        ("                dataset_sha256=plan['dataset_sha256']))\n",
         "                dataset_sha256=plan['dataset_sha256'], reward_contract=plan['reward']))\n"),
        ('            local_gradients = [p.grad.to_local() if hasattr(p.grad, \'to_local\') else p.grad\n',
         "            _gspo_resident.reduce(plan, policy, torch, dist, result)\n"
         "            if plan.get('capture_gradients'):\n"
         "                torch.save({name: (p.grad.to_local() if hasattr(p.grad, 'to_local') else p.grad).detach().cpu()\n"
         "                    for name, p in policy.named_parameters() if p.requires_grad and p.grad is not None},\n"
         "                    output / ('step' + str(step+1) + '-before-clip-gradients.pt'))\n"
         '            local_gradients = [p.grad.to_local() if hasattr(p.grad, \'to_local\') else p.grad\n'),
        ('                    loss.backward()\n',
         '                    _gspo_profile.start(torch, rank, step)\n'
         '                    loss.backward()\n'
         '                    del loss, new, hidden, ids, positions, old\n'
         '                    _gspo_profile.stop()\n'),
        ('                with qat_train_attention.cpu_saved_tensors(torch):\n',
         '                with _gspo_resident.scope(plan, policy, torch, result), _reuse_scope(plan, policy, native_marlin, result), _gspo_resident.saved_tensors(plan, torch, qat_train_attention):\n'),
    ]
    for before, after in edits:
        if source.count(before) != 1 or after in source:
            raise ValueError('Retained QAT worker seam changed: ' + before[:100])
        source = source.replace(before, after, 1)
    ast.parse(source)
    return source


def run(plan, output):
    if (plan['objective'] != 'GSPO' or plan['group_size'] != 2 or plan['lora_rank'] != 32
            or plan['context_cap'] != 32768 or plan['learner_attention'] not in ('native', 'sft_fused', 'native_pack')
            or plan['mode'] not in ('pilot', 'sustained')
            or (plan['epsilon_low'], plan['epsilon_high'], plan['beta'], plan['learning_rate'])
               != (.0003, .0004, 0., 1e-5)):
        raise ValueError('Explicit large GSPO recipe contract required')
    info = (Path(plan['model_path']) / 'model.safetensors').stat()
    if [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns] != plan['checkpoint_stat']:
        raise ValueError('Selected QAT checkpoint changed after preparation')
    sys.path.insert(0, plan['source_dir'])
    spec = importlib.util.spec_from_file_location('large_gspo_native_pipeline', Path(plan['source_dir']) / 'native_qat.py')
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    profile = Profile(plan, output)
    namespace = {**vars(native), '_gspo_objective': large_gspo_objective,
        '_gspo_attention': large_gspo_attention, '_gspo_profile': profile, '_reuse_scope': reuse_scope,
        '_gspo_resident': large_gspo_resident, '_gspo_actor_control': large_gspo_actor_control}
    if not plan['replay_groups'] or plan.get('replay_calibration'):
        namespace.update(pack=large_gspo_data.pack, reward=large_gspo_data.reward)
    exec(compile(render_worker(inspect.getsource(native.run)), str(__file__) + ':GSPO', 'exec'), namespace)
    try:
        return namespace['run'](plan, output)
    finally:
        profile.finish()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    raise SystemExit(run(json.loads(args.plan.read_text()), args.output / ('rank' + os.environ['RANK'])))
