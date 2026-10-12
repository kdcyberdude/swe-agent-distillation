"""Default-off source audit; prepare a held mask/primal/conditional-VJP decision."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
JOBS=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'
PREFIX='baseline32k-small-sft-window-first-divergence-plan-v1'


def read(path):
    path=Path(path);assert path.stat().st_size<2**20
    return json.loads(path.read_text())


def ref(path):
    path=Path(path);s=path.stat();assert s.st_size<2**20
    before=(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    raw=path.read_bytes();a=path.stat()
    assert before==(a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_ctime_ns)
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def shared_signature(row):
    value=row['shared']
    return value['mapping_id'],{kind:(entry['producer'],tuple(
        (t['identity'],tuple(t['shape']),tuple(t['stride']),t['dtype'],t['requires_grad'],t['version'])
        for t in entry['tensors'])) for kind,entry in value['entries'].items()}


def prepare():
    assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    output=HERE/(PREFIX+'.json');note=HERE/(PREFIX+'.md')
    assert not output.exists() and not note.exists()
    pilot_path=HERE/'baseline32k-small-SFT-native-window-pilot-readout-v1.json'
    ablation_path=HERE/'baseline32k-small-SFT-checkpoint-ablation-recovery-readout-v1.json'
    operation_path=HERE/'baseline32k-small-sft-window32k-diagnostic-readout-v2.json'
    pilot,ablation=read(pilot_path),read(ablation_path)
    assert not pilot['numerical_qualified'] and not ablation['numerical_qualified']
    rank=pilot['per_rank'][0];metrics=ablation['per_rank'][0]['comparisons']
    traces=[]
    for index in range(6):
        path=JOBS/'baseline32k-small-SFT-checkpoint-earlystop-ablation-v1/worker'/f'rank{index}.checkpoint-provenance.json'
        trace=read(path);assert trace['capture_complete'] and not trace['overflow'] and not trace['restoration_errors']
        rows=[r for r in trace['rows'] if r['repetition']==1]
        entries=[r for r in rows if r['event']=='attention_entry']
        forward=[r for r in entries if r['phase']=='forward'];replay=[r for r in entries if r['phase']=='recompute']
        assert [r['layer'] for r in forward]==list(range(35)) and [r['layer'] for r in replay]==list(reversed(range(35)))
        writers=[r['layer'] for r in forward if r['is_writer']];assert writers==[13,14]
        readers=[r['layer'] for r in forward if r['is_reader']];assert readers==list(range(15,35))
        by_layer={r['layer']:r for r in replay};changed=[r['layer'] for r in forward if r['is_reader'] and shared_signature(r)!=shared_signature(by_layer[r['layer']])]
        assert not changed
        traces.append(dict(rank=index,reference=ref(path),original_forward_order='0..34',
            replay_order='34..0',KV_writers=writers,shared_reader_range='15..34 (20)',
            changed_reader_identity_or_version_layers=changed,tensor_values_compared=False,
            checkpoint_exit_types=dict(Counter(str(r.get('error')) for r in rows if r['event']=='checkpoint_exit'))))
    sources=[ROOT/'benchmarks/training_perf/sft.py',
        HERE/'baseline32k-small-SFT-native-window-pilot-binding-v1.py',
        HERE/'baseline32k-small-SFT-native-window-pilot-worker-v1.py',
        HERE/'baseline32k-small-SFT-checkpoint-ablation-observer-v1.py',
        HERE/'baseline32k-small-SFT-checkpoint-ablation-worker-v1.py',
        HERE/'baseline32k-small-sft-window-attention-operation-v1.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/models/gemma4/modeling_gemma4.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/modeling_layers.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/utils/checkpoint.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/masking_utils.py',
        ROOT/'benchmarks/.venv/lib/python3.12/site-packages/transformers/integrations/sdpa_attention.py']
    fixture_prep=read(HERE/'baseline32k-small-sft-window32k-diagnostic-PREP-v2.json')
    metadata=fixture_prep['fixture_metadata']
    assert metadata['layer']==33 and metadata['rank']==2 and metadata['source_repetition']==0
    plan=dict(schema='baseline32k_small_SFT_window_first_local_divergence_plan_v1',prepared_UTC=datetime.now(timezone.utc).isoformat(),
        default_off=True,dispatch_allowed=False,actual_first_local_numeric_mismatch='UNKNOWN',
        owned_source=ref(Path(__file__).resolve()),source_evidence=[ref(p) for p in sources],
        earned_receipts=[ref(p) for p in (pilot_path,ablation_path,operation_path)],checkpoint_metadata_audit=traces,
        observed=dict(pilot_raw_gradient_max_relative_L2=rank['components']['raw_gradient']['relative_L2_max'],
            early_stop_disabled_raw_gradient_max_relative_L2=metrics['native']['relative_L2_max'],
            early_stop_vs_default_candidate_max_relative_L2=metrics['candidate_default']['relative_L2_max'],
            worst_reduced_parameter=rank['worst_retained_raw_gradient']['parameter_name'],
            reduced_replicas_are_not_six_local_failures=True,all50_structural_zero_A_gradients_preserved=True),
        conclusions=[
            'Disabling checkpoint early stop does not repair the gradient discrepancy; do not repeat this ablation.',
            'Shared readers15..34 use identical retained map/tensor IDs, versions, shapes/strides and producer tags between forward/recompute on every rank. This weakens simple map substitution, but is not tensor-value equality or a native/candidate replay comparison.',
            'Layer33 actual_mask is UNKNOWN: the fixture retains no passed mask. Its operation reconstructs a source-derived BOOL predicate. Close FW/VJP agreement under that predicate does not establish equivalence to the mask actually passed by HF.',
            'The only retained actual attention primal/incoming is candidate warmup rank2/local33; its dQ support is47 late supervised queries. Its conditional VJP does not test early-layer broad incoming or establish the first primal difference.',
            'Reduced parameter gradients and aggregate loss cannot locate a first local activation/VJP error. Primal loss differences precede backward, so a pure backward early-stop explanation is incomplete.'],
        retained_fixture=dict(metadata_layer=33,source_repetition=0,rank=2,payload_metadata=metadata['payload'],
            payload_read_bytes=0,new_layer1_operand_or_incoming_values_available=False,
            actual_passed_mask='UNKNOWN',mask_captured=fixture_prep['mask_captured'],
            reusable='Reuse immutable primitive/reference/metric source and checkpoint/input receipts, not assumed mask equivalence. Reuse paid layer33 numerical results; optional sparse native33 primal anchors can compare against its represented Q/K/V/Y without another candidate model run.'),
        highest_value_decision='First establish the effective passed mask/call contract, then compare conditional FORWARD on identical native early-layer1 Q/K/V against the window primitive. Only interpret VJP after primal and mask agreement. Layer1 is an early targeted probe, not a located first divergence.',
        effective_mask_contract=dict(
            retained_fixture_runtime_equivalence='UNKNOWN',
            source_conditional_formula='Pinned HF sliding_window_overlay(512) AND causal_mask_function gives kv<=q and kv>q-512, ONLY if the witnessed path has equal Q/K lengths, offsets0, no cache/padding/packing/custom overlays, config.is_causal true and no mask mutation.',
            actual_call_fields=['mask presence/dtype/shape/stride/device/requires_grad/identity/version',
                'module.is_causal; explicit kwargs is_causal; effective HF SDPA is_causal',
                'Q/K/V shapes/strides/dtype; q_length/kv_length; q_offset/kv_offset',
                'scale/dropout/window/softcap/position_bias',
                'mask producer source identity and input attention_mask/past_key_values/position_ids/overlay arguments'],
            HF_is_causal_rule='q_length>1 AND attention_mask is None AND explicit-or-module causal flag. A non-null BOOL mask makes effective HF SDPA is_causal False; the window custom_mask1 is a separate primitive contract, not the same runtime flag.',
            actual_mask_rows='Predeclare deduplicated legal rows:0,1,255,256,510,511,512,513,1023,16383,16384,T-513,T-512,T-511,T-257,T-256,T-255,T-2,T-1,loss_start-1; retain every actual key entry for these rows (<=32*T BOOL bytes).',
            sample_scope='Actual selected rows only. Sample agreement never certifies the full mask. Full predicate equivalence requires a source-derived construction proof AND observed unchanged producer/call conditions; otherwise whole-mask equivalence stays UNKNOWN.',
            no_full_mask_copy=True,full_mask_device_scan_proposed=False),
        minimal_future_patch=[
            dict(point='Original SDPA registry callback on rank2/layer1, first original repetition0 forward',
                source='baseline32k-small-SFT-native-window-pilot-binding-v1.py:binding/capture pattern; sft.py:states=hidden(ids)',
                change='Always delegate original native SDPA and return identical Y/weights. CPU-copy postnorm/RoPE Q/K/V and actual Y before CPU contiguous conversion. Record actual mask/call contract first; do not install window attention in the model.'),
            dict(point='Native returned attention Y Tensor hook, before unchanged o_proj/decoder residual',
                source='Gemma4TextAttention.forward attention_interface return then reshape/o_proj',
                change='Copy actual incoming once to the same bounded native-layer1 fixture; returnNone so the original incoming is unchanged. Record context/repetition/layer/rank, source/input/initial-adapter identities, dtype/strides and nonzero support.'),
            dict(point='Actual mask creation and the native attention call receiving that SAME mask',
                source='Gemma4TextModel mask_kwargs/create_sliding_window_causal_mask; masking_utils._preprocess_mask_arguments/sdpa_mask; sdpa_attention_forward',
                change='Delegate original mask construction, record its actual inputs and mask identity/version, and CPU-copy only predeclared full key rows as views. Verify actual attention receipt of that object and record effective causal/scaling/length/stride arguments. No full N*N copy or guessed predicate; unknown producer/packing/offset conditions hold full-mask equivalence unknown.'),
            dict(point='Native layer33 first-primal anchors corresponding to the EXISTING candidate warmup fixture',
                source='Original registry callback, rank2/repetition0/layer33; retained candidate operands.safetensors metadata',
                change='Capture only first/middle/last8 query/token rows of native Q/K/V/Y as CPU copies of GPU views, <=256KiB, with exact positions and common initial adapter/input/source/reset joins. After closure compare retained candidate byte ranges at those positions. This reuses candidate primal evidence without another candidate training pass; sampled divergence can narrow upstream-vs-conditional-output, but is not proof of the first differing layer.'),
            dict(point='Existing completed backward/synchronize/all100 finite preclip-gradient frontier',
                source='sft.py loss.backward, synchronization, gradient validation, immediately before clip/optimizer.step',
                change='Run one original six-rank repetition0 diagnostic sweep with common initial adapters/input IDs and original objective/DDP. All ranks finish original backward/collectives, then a specifically caught diagnostic stop before the first clip/Adam. Preserve cleanup; no repetition1/reset/Adam, no extra allreduce, no success inferred from an abort.'),
            dict(point='After capture job closes and original owned resources are released',
                source='Existing window32k diagnostic operation plus tiled local FP32 reference',
                change='First compare captured native Y with windowNone FORWARD on identical native layer1 Q/K/V under verified mask/call conditions. Stop causal interpretation if mask is unresolved or forward fails. Only after primal agreement compare complete input VJP with actual incoming and existing declared bounds. OptionalS1 follows an observed None discrepancy only.')],
        future_capture_bounds=dict(root_dispatch_only=True,all_six_exclusive=True,reserved_GPU_indices=list(range(6)),GPU6_excluded=True,
            capture_rank=2,capture_layer=1,worker_seconds=100,controller_seconds=110,queue_seconds=120,
            CPU_threads=26,host_RAM_GiB=128,device_caps='Copy exact paid native small-SFT allocation; no increase.',
            fixture_bytes_max=512*2**20,extra_GPU_clone_bytes=0,metadata_bytes_max=2*2**20,disk_headroom_bytes=8*2**30,
            expected_fixture_tensor_bytes=428806144,mask_rows_bytes_max=32*32768,primal_anchor_bytes_max=256*2**10,
            measured_Adam_steps=0,warmup_Adam_steps=0,loss_DDP_scaling_unchanged=True,
            why_cheaper_retained_data_insufficient='No actual early-layer operands/incoming or passed mask rows were retained. Native profile retains reduced gradients/state/trace; candidate33 fixture covers a different layer, primal and sparse incoming. One clean native FW/BW sweep supplies both conditional primal and real incoming without warmup Adam/reset, another model pilot, or a repeated paid operation.'),
        future_operation_bounds=dict(root_dispatch_only=True,worker_seconds=80,controller_seconds=90,queue_seconds=100,
            all_six_exclusive=True,compute_GPU_index=2,CPU_threads=4,host_RAM_GiB=8,device_GiB=8,
            output_bytes_max=64*2**20,new_packages=False,new_model_downloads=False,new_FP32_reference_required_for_new_operands=True),
        decision_tree=[
            'If actual mask/call witnesses differ from the primitive contract, resolve that semantic/primal mismatch first; generated mask rows do not authorize a VJP conclusion.',
            'If identical-input conditional FORWARD fails, localize native-vs-window Y by row/head before any backward/cache explanation. Native33 vs retained candidate33 input/output anchors are a separate sampled primal correspondence test.',
            'Only after mask and conditional FORWARD agreement, if input VJP fails, localize dQ versus dK/dV and query blocks. Worst layer1 reduced parameter error did not locate this boundary.',
            'If conditional FW/VJP and sampled primal anchors agree, whole-model accuracy still stays held. A later matched original/recompute VALUE frontier comparison from the common checkpoint is required; IDs/version witnesses do not provide it.',
            'Checkpoint/cache changes require an actual value or producer mismatch first. No generic immutable-UserDict copy, extra checkpoint/replay elimination or tolerance widening now.'],
        gain_mechanism='A safe local512 implementation can remove unnecessary masked-score work in28/35 local layers. Historical8166 operation speedup12.53x and32K pilot~15s are provisional; releasing the .719 gradient hold is necessary before any sustained MFU claim.',
        numerical_policy='Reuse existing declared finite/coordinate-RMS/relative-L2 and exact whole-zero-component guards; exact output hashes remain diagnostics. New incoming requires its own FP32 arithmetic, not reuse of different layer33 reference tensors.',
        current_dependencies=['Root-held vLLM M2 profile-v3 controls all0..5; no admission/dispatch during it.',
            'Root must approve the no-Adam diagnostic frontier/resource reserve and independently review executable capture code; this document is not that packet.',
            'FA4 stride/mask/future-tail repairs are a separate candidate. They do not repair or qualify the stock-window full-pilot discrepancy.'],
        framework_CUDA_Docker_model_tensor_payload_calls_or_reads=0,qualification=dict(numerical=False,training_quality=False,performance=False,sustained_MFU=False))
    output.open('x').write(json.dumps(plan,indent=2)+'\n')
    note.open('x').write('''# Small SFT: first local divergence still unknown

The full window pilot fails with a maximum raw-gradient relative L2 difference of 0.71869. Disabling checkpoint early stop leaves 0.71268; this paid ablation did not repair the problem. Each run's six identical reduced gradients represent one reduction result, not six independently located failures.

The retained ledgers show forward layers 0–34, replay 34–0, local/global KV writers 13/14, and all 20 shared readers retaining their map, tensor identities, versions and producer tags during replay on every rank. Values were not compared. A map substitution or early-stop-only repair has little current support. The primal loss difference also requires investigating forward semantics.

The layer 33 operation fixture retains no actual passed mask. Its reconstructed predicate and close FW/VJP agreement do not prove equivalence to the HF runtime mask. Only 47 dQ query rows are active. The worst reduced gradient is layer 1 v_proj.lora_B; that does not locate the first local difference.

The next decision starts with the actual mask and conditional forward. On native rank 2/layer 1, capture Q/K/V/Y, real incoming, effective causal/scale/window/length/stride arguments, mask-producer witnesses and predeclared actual mask rows. HF passes effective is_causal=False when a mask is present; the window primitive's causal flag is a separate contract. Never infer full-mask equivalence from selected rows. Require the pinned construction path and unchanged runtime conditions, or keep that equivalence unknown.

The native sweep also captures small layer 33 Q/K/V/Y anchors matching the existing candidate fixture, with common initial adapter/input identities. Reuse those candidate bytes for a sampled primal comparison; do not rerun its training or arithmetic. No earlier-layer operands, incoming or passed mask were retained, so one native FW/BW sweep is needed for the early probe. Complete original collectives and finite-gradient checks, then stop cleanly before clip/Adam: no warmup update, reset, or repeated full pilot.

After closure, compare window forward with the captured native Y on identical operands and the verified mask contract. Resolve any primal/mask difference first. Only then interpret input VJP. Agreement would still leave the full-model hold and require later paired checkpoint VALUE comparisons. No cache rewrite or tolerance widening is justified yet.

Future capture limits: 100/110/120 seconds worker/controller/queue, original all-six allocation, 26 CPUs/128 GiB host, 512 MiB fixture, at most 1 MiB mask rows and 256 KiB primal anchors, 8 GiB disk floor, zero Adam. Future operation: 80/90/100 seconds, GPU 2 compute/all-six exclusive, 8 GiB device/host. Root must review and admit executable code; current vLLM profiling owns the cards.

A qualified local window could remove masked score work in 28 layers. Historical 12.53× operation timing and roughly 15-second failed-pilot timing remain provisional, with no 32K sustained-MFU qualification. The FA4 mask/future-tail repair stays separate. Exact receipts, source pins and limits are in the adjacent JSON.
''')
    assert not any(name in sys.modules for name in ('torch','triton','numpy','transformers','safetensors'))
    print(json.dumps(dict(prepared=True,first_local_mismatch='UNKNOWN',JSON=ref(output),markdown=ref(note),GPU_framework_payload_calls=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:prepare()
    else:print('{"default_off":true,"GPU_framework_payload_calls":0}')
