"""CPU metadata-only synthetic checks; no active training/source/result read."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE=Path(__file__).resolve().parent
READER=HERE/'baseline32k-unsloth-GRPO-reference-readout-v5.py'
PROOF=HERE/'baseline32k-unsloth-GRPO-reference-readout-CPUproof-v5.json'

def main():
    start=time.monotonic();assert os.sched_getaffinity(0)=={44}
    previous_proof=json.loads(PROOF.read_text()) if PROOF.exists() else None
    spec=importlib.util.spec_from_file_location('_closed_metadata_reader',READER);reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    rows=[]
    for step in range(1,101):
        audited=step in (2,100)
        rows.append(dict(step=step,parameter_audit_performed=audited,genuine_effective_update=True if audited else None,
            actual_nonzero_GRPO_signal=True,finite_gradients=True if audited else None,finite_parameters=True if audited else None,
            gradient_norm=1 if audited else None,parameter_delta_L2=.1 if audited else None,changed_parameter_coordinates=4 if audited else None,
            learning_rates=[0 if step==1 else 5e-6],wall_seconds=1.))
    fixture=dict(actual_global_step=100,steps=rows,loss_inputs=[dict(active_completion_tokens=10,prompt_tokens=3,current_reward_group_index=0,host_call_seconds=.1)]*200,
        reward_groups=[],generation=[dict(host_call_seconds=40)],rollouts=[dict(host_call_seconds=50)],training_calls=[dict(host_call_seconds=.15)]*200,
        verified_genuine_GRPO_updates=2,closed=True,passed=True,stage='complete',training_wall_seconds=102,actual_optimizer_calls=100,
        effective_GRPOConfig_after_trainer=dict(gradient_accumulation_steps=2,max_steps=100),
        checkpoints=[dict(label='step-'+str(s),global_step=s,seconds=.5,fsync_seconds=.1) for s in (20,40,60,80)])
    data=reader.interpret(fixture)
    assert data['actual100_steps_complete'] and data['verified_genuine_effective_updates']==2 and data['unknown_parameter_update_coverage']==98
    assert data['step_wall_sum_excludes_boundary_checkpoint_seconds']==100 and data['periodic_checkpoint_writer_and_fsync_seconds']==2
    assert abs(data['periodic_checkpoint_fsync_seconds_nested']-.4)<1e-12 and data['actual_optimizer_calls_per_training_wall_second']==100/102
    assert sum(p['sum'] or 0 for p in data['phase_host_seconds'].values())>102 and 'not a partition' in data['phase_scope']
    assert data['useful_MFU'] is None and data['qualified_PCIe_P2P_bandwidth'] is None and data['exact_common_window_board_energy'] is None and data['broader_convergence_qualification'] is False
    partial=copy.deepcopy(fixture);partial.update(steps=rows[:60],loss_inputs=fixture['loss_inputs'][:120],actual_global_step=None,closed=False,passed=False,
        stage='training',verified_genuine_GRPO_updates=1,training_wall_seconds=None)
    d=reader.interpret(partial);assert d['last_retained_completed_callback_step']==60 and not d['actual100_steps_complete'] and d['actual_optimizer_calls_per_training_wall_second'] is None
    unfinished=copy.deepcopy(fixture);unfinished['steps'][-1]['wall_seconds']=None
    assert not reader.interpret(unfinished)['actual100_steps_complete'] and reader.interpret(unfinished)['last_retained_completed_callback_step']==99
    duplicated=copy.deepcopy(fixture);duplicated['steps'][98]['step']=98
    assert not reader.interpret(duplicated)['actual100_steps_complete']
    noLR=copy.deepcopy(fixture);noLR['steps'][1]['learning_rates']=[0]
    try:reader.interpret(noLR);raise RuntimeError('Zero-LR genuine update admitted')
    except AssertionError:pass
    no_updates=copy.deepcopy(fixture);no_updates.update(steps=[],loss_inputs=[],actual_global_step=0,training_wall_seconds=0,verified_genuine_GRPO_updates=0,passed=False)
    assert reader.interpret(no_updates)['actual_optimizer_calls_per_training_wall_second'] is None
    assert reader.source_limits(b'MAX_OUTPUT=2*2**30\nMAX_FILE_PAYLOAD=380*2**20\nMAX_STEPS=100\n')==dict(MAX_OUTPUT=2*2**30,MAX_FILE_PAYLOAD=380*2**20,MAX_STEPS=100)
    with tempfile.TemporaryDirectory(prefix='baseline32k-readout5-CPUfixture-') as temporary:
        root=Path(temporary);payload=root/'adapter_model.safetensors';payload.write_bytes(b'CPU_SYNTHETIC_FIXTURE')
        # Path.read_bytes/read_text interception proves checkpoint stat helper never opens payload.
        before_bytes=Path.read_bytes;before_text=Path.read_text
        def forbidden(*a,**k):raise RuntimeError('Payload was opened by metadata helper')
        Path.read_bytes=forbidden;Path.read_text=forbidden
        try:
            cp=dict(label='step-20',global_step=20,files=[dict(path='adapter_model.safetensors',bytes=payload.stat().st_size,sha256='worker-reported-only')],seconds=.5,fsync_seconds=.1,durability='fsync recorded')
            out=reader.checkpoint_metadata(root,dict(checkpoints=[cp]));assert out[0]['actual_serialized_bytes']==payload.stat().st_size
            assert out[0]['periodic_boundary_in_training'] and not out[0]['files'][0]['payload_hash_independently_rechecked']
            missing=copy.deepcopy(cp);missing['files'][0]['path']='missing.pt'
            assert reader.checkpoint_metadata(root,dict(checkpoints=[missing]))[0]['actual_serialized_bytes'] is None
            escape=copy.deepcopy(cp);escape['files'][0]['path']='../escape.pt'
            try:reader.checkpoint_metadata(root,dict(checkpoints=[escape]));raise RuntimeError('Path escape admitted')
            except AssertionError:pass
            link=root/'symlink.pt';link.symlink_to(payload);symbolic=copy.deepcopy(cp);symbolic['files'][0]['path']='symlink.pt'
            try:reader.checkpoint_metadata(root,dict(checkpoints=[symbolic]));raise RuntimeError('Symlink payload admitted')
            except AssertionError:pass
        finally:Path.read_bytes=before_bytes;Path.read_text=before_text
        # Whole actual main route must stop before any durable or pinned-source read on running state.
        reader.B=root/'results';reader.HERE=root/'research';reader.HERE.mkdir()
        label='baseline32k-unsloth-GRPO-reference-v5';job=reader.B/'gpu_queue/jobs'/label;durable=reader.B/label;output=reader.HERE/'baseline32k-unsloth-GRPO-reference-readout-fixture.json'
        reads=[]
        def no_terminal(path,*a,**k):
            reads.append(str(path));assert path.name=='receipt.json';return dict(label=label),dict(path=str(path),sha256='fixture')
        reader.read=no_terminal
        try:reader.main(job,durable,output);raise RuntimeError('Running result admitted')
        except AssertionError:pass
        assert len(reads)==1 and not output.exists()
        reader.read=lambda path,*a,**k:(dict(label=label,finished_utc='CPU-FIXTURE-CLOSED'),dict(path=str(path),sha256='fixture'))
        reader.main(job,durable,output);unknown=json.loads(output.read_text())
        assert unknown['passed'] is False and unknown['actual_training_result'] is None and unknown['durable_output_metadata_not_opened'] is True
    default=subprocess.run([sys.executable,'-B',str(READER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['running_outputs_read'] is False
    result=dict(passed=True,retained_previous_preparation=previous_proof,reader=dict(path=str(READER),sha256=hashlib.sha256(READER.read_bytes()).hexdigest()),
        fixture_only=True,actual_live_worker_source_result_payload_reads=0,framework_GPU_Docker_queue_AP_Git_network_calls=0,
        actual100_two_audits98unknown_not100genuine=True,inflight_optimizer_callback_not_completed_global_step=True,partial60_no_configured100_rate=True,duplicate_step_and_zeroLR_true_update_negatives_rejected=True,
        nested_phase_and_boundary_fsync_accounting=True,checkpoint_metadata_never_opens_payload=True,missing_checkpoint_unknown_path_escape_symlink_rejected=True,
        whole_main_running_queue_stops_before_durable_source_reads=True,missing_terminal_parent_unknown_no_durable_read=True,
        actual_closed_readout_generated=False,default_off=json.loads(default.stdout),seconds=time.monotonic()-start)
    PROOF.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':main()
