"""Synthetic 32k capacity diagnostic on the existing BF16 rank32 policy.

This cannot qualify serving parity, GRPO rewards, an update, or a pilot.
Actual CUDA execution requires a separately reviewed original six GPU lease.
"""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import resource
import re
import subprocess
import time
import traceback

import torch
import torch.distributed as dist

import qat_bf16_recomputed_policy_v9 as factory
import qat_bf16_softcap_logprobs_v1 as scoring
import qat_full_update as old
from qat_backward_probe import gradient_audit
from qat_load_probe import require_lease, verify_rank_gpu
from learner_suffix_discriminator_v2 import atomic_new_json

ROOT, BASE = old.ROOT, old.BASE
TOKENS, PROMPT_TOKENS, OUTPUT_TOKENS = 32768, 16384, 16384
RUN_ID = "BF16CONTEXT32KBACKWARD12"
OUT = ROOT / "grpo_workstation_lab/experiments" / RUN_ID
MANIFEST = OUT / "manifest.json"
UNIT = 'grpo-lab-bf16context32kbackward12.service'


def duration_us(value):
    pieces = re.findall(r'(\d+)(h|min|ms|us|s)', value)
    if not pieces or ''.join(n + u for n, u in pieces) != value.replace(' ', ''):
        raise RuntimeError('Unbounded or unknown systemd duration')
    scale = {'h':3600000000, 'min':60000000, 's':1000000, 'ms':1000, 'us':1}
    return sum(int(n) * scale[u] for n, u in pieces)


def original_owner_gate(manifest, owner):
    expected_group = f'/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service/app.slice/{UNIT}'
    props = subprocess.run(['systemctl', '--user', 'show', UNIT, '-p', 'ActiveState',
        '-p', 'MainPID', '-p', 'InvocationID', '-p', 'ControlGroup', '-p', 'CPUQuotaPerSecUSec',
        '-p', 'MemoryMax', '-p', 'MemorySwapMax', '-p', 'RuntimeMaxUSec', '-p', 'TimeoutStopUSec',
        '-p', 'KillMode', '-p', 'Restart'], capture_output=True, text=True, check=True, timeout=8)
    props = dict(line.split('=',1) for line in props.stdout.splitlines() if '=' in line)
    if (props.get('ActiveState') != 'active' or int(props.get('MainPID','0')) != owner['main_pid']
            or owner['main_pid'] <= 1 or props.get('InvocationID') != owner['invocation_id']
            or props.get('InvocationID') != os.environ.get('INVOCATION_ID')
            or props.get('ControlGroup') != expected_group or owner.get('control_group') != expected_group
            or Path('/proc/self/cgroup').read_text().strip() != '0::' + expected_group
            or Path(f"/proc/{owner['main_pid']}/cgroup").read_text().strip() != '0::' + expected_group):
        raise RuntimeError('Original capacity systemd launcher or worker cgroup differs')
    command = manifest['command']
    entry = command.index(str(ROOT / 'benchmarks/.venv/bin/torchrun'))
    allowed = [command[entry:], [str(ROOT / 'benchmarks/.venv/bin/python'), *command[entry:]]]
    actual = [s.decode() for s in Path(f"/proc/{owner['main_pid']}/cmdline").read_bytes().split(b'\0') if s]
    env = Path(f"/proc/{owner['main_pid']}/environ").read_bytes().split(b'\0')
    if actual not in allowed or f"INVOCATION_ID={owner['invocation_id']}".encode() not in env:
        raise RuntimeError('Original capacity launcher command or environment differs')
    tick = int(Path(f"/proc/{owner['main_pid']}/stat").read_text().rsplit(')',1)[1].split()[19])
    req = manifest['resource_request']
    if (tick != owner['main_start_ticks'] or duration_us(props['CPUQuotaPerSecUSec']) != req['cpu_threads']*1000000
            or int(props['MemoryMax']) != int((req['host_ram_peak_gib_estimate']+req['host_ram_reserve_gib'])*1024**3)
            or props['MemorySwapMax'] != '0' or duration_us(props['RuntimeMaxUSec']) != req['timeout_seconds']*1000000
            or duration_us(props['TimeoutStopUSec']) != req['timeout_stop_seconds']*1000000
            or props.get('KillMode') != 'control-group' or props.get('Restart') != 'no'):
        raise RuntimeError('Original capacity effective resource bounds differ')
    state = json.loads((ROOT / 'grpo_workstation_lab/orchestration/state.json').read_text())
    rows = [r for r in state['active_lab_jobs'] if r.get('id') == RUN_ID]
    if (len(rows) != 1 or rows[0].get('unit') != UNIT or rows[0].get('main_pid_at_launch') != str(owner['main_pid'])
            or any(rows[0].get(k) != req[k] for k in ('gpu_uuids','ports','cpu_threads',
                'host_ram_peak_gib_estimate','host_ram_reserve_gib','docker_slots','timeout_seconds'))):
        raise RuntimeError('Original capacity shared resource lease differs')


def diagnostic_inputs(config, device):
    ids = torch.arange(TOKENS, device=device, dtype=torch.long) % 256 + 42
    ids[0] = config.bos_token_id
    if ids.max().item() >= config.vocab_size:
        raise ValueError("Synthetic diagnostic IDs exceed the actual vocabulary")
    return ids, torch.arange(PROMPT_TOKENS, TOKENS, device=device, dtype=torch.long)


def forward_backward(policy, ids, positions, phase_callback=None):
    if ids.numel() != TOKENS or positions.numel() != OUTPUT_TOKENS:
        raise ValueError("Capacity requires exactly16384prompt plus16384action tokens")
    # The frozen learner already uses pageable CPU activation storage.
    with old.activation_storage_context("cpu"):
        hidden = policy(ids.unsqueeze(0)).squeeze(0)
        if phase_callback is not None:
            phase_callback("after_model_forward", None)
        scores = scoring.selected_logprobs(hidden, policy.lm_head, ids, positions,
            chunk_size=128, softcap=policy.config.final_logit_softcapping)
        loss = -scores.float().mean()
    if not torch.isfinite(loss):
        raise RuntimeError("Nonfinite synthetic diagnostic loss")
    if phase_callback is not None:
        phase_callback("before_loss_backward", loss.detach().float().item())
    loss.backward()
    return loss.detach().float().item()


def execution_gate():
    require_lease(BASE)
    manifest = json.loads(MANIFEST.read_text())
    if (manifest.get("id") != RUN_ID or manifest.get("synthetic_capacity_only") is not True
            or manifest.get("sequence_tokens") != TOKENS or manifest.get("optimizer_steps") != 0):
        raise RuntimeError("Exact32k capacity manifest differs")
    for relative, expected in manifest["source_sha256"].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Capacity source changed: {relative}")
    admission = json.loads((OUT / "parent_admission_v1.json").read_text())
    # Root writes the original systemd launch owner after its launch returns.
    # Wait for that receipt before any CUDA context or model loading.
    owner_path = OUT / 'parent_owned_v1.json'
    deadline = time.monotonic() + 30
    while not owner_path.is_file() and time.monotonic() < deadline:
        time.sleep(.1)
    owner = json.loads(owner_path.read_text())
    if (admission.get("manifest_sha256") != hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
            or owner.get("invocation_id") != os.environ.get("INVOCATION_ID")):
        raise RuntimeError("Original capacity admission or cgroup differs")
    original_owner_gate(manifest, owner)
    report = ROOT / admission["review_path"]
    decision = json.loads(report.read_text())
    if (hashlib.sha256(report.read_bytes()).hexdigest() != admission["review_sha256"]
            or decision.get("approval_marker") != "APPROVED_BF16_CONTEXT32K_BACKWARD_V3"
            or decision.get("manifest_sha256") != admission["reviewed_prior_manifest_sha256"]):
        raise RuntimeError("Exact independent capacity approval differs")
    verification_path = OUT / 'parent_focused_verification_v1.json'
    verification = json.loads(verification_path.read_text())
    if (hashlib.sha256(verification_path.read_bytes()).hexdigest() != admission['focused_verification_sha256']
            or verification.get('manifest_sha256') != admission['manifest_sha256']
            or verification.get('source_sha256') != manifest['source_sha256']
            or verification.get('actual_global_geometry_primitive_pass') is not True
            or verification.get('root_authorized_focused_delta') is not True
            or verification.get('norm_CPU_outputs_gradients_pass') is not True):
        raise RuntimeError('Focused root verification does not bind the diagnosed RMSNorm repair')
    return manifest


def require_custom_backward_review(manifest):
    # Load the unchanged reviewed weights while the focused source review runs.
    # The new attention path cannot execute until root binds that review.
    gate_path = OUT / 'parent_custom_backward_review_admission_v1.json'
    deadline = time.monotonic() + 90
    while not gate_path.is_file() and time.monotonic() < deadline:
        time.sleep(.2)
    gate = json.loads(gate_path.read_text())
    if (gate.get('invocation_id') != os.environ['INVOCATION_ID']
            or gate.get('manifest_sha256') != hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
            or gate.get('source_sha256') != manifest['source_sha256']):
        raise RuntimeError('Focused review admission is not bound to this original capacity worker')
    review_path = ROOT / gate['review_path']
    review = json.loads(review_path.read_text())
    if (hashlib.sha256(review_path.read_bytes()).hexdigest() != gate['review_sha256']
            or review.get('capacity_diagnostic_decision') != 'approved'
            or review.get('approval_marker') != 'APPROVED_CPU_ACCUMULATED_BACKWARD_V7_CAPACITY_DIAGNOSTIC'):
        raise RuntimeError('Focused custom backward review does not approve this synthetic capacity diagnostic')
    for relative,expected in review['source_sha256'].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Focused custom backward source changed: {relative}')


    # The independent review covers unchanged forward and accumulation math.
    # The routine storage/copy delta has a separate exact CPU and lifetime proof.
    delta_path = ROOT / gate['root_transfer_delta_proof_path']
    delta = json.loads(delta_path.read_text())
    if (hashlib.sha256(delta_path.read_bytes()).hexdigest() != gate['root_transfer_delta_proof_sha256']
            or delta.get('actual_CPU_returncode') != 0
            or not delta.get('CPU_outputs_all_QKV_gradients_exact_attention7')
            or not delta.get('four_head_accumulation_loop_exact_source_equal')
            or not delta.get('forward_same_inherited_function')):
        raise RuntimeError('Focused attention return-delta checks failed')
    for relative, expected in delta['source_sha256'].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Attention return-delta source changed: {relative}')


def run():
    manifest = execution_gate()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    identity = verify_rank_gpu(rank)
    if torch.cuda.device_count() != 6:
        raise RuntimeError("Exactly six selected devices are required")
    started = time.monotonic()
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    metadata = {"rank": rank, **identity, "worker_pid": os.getpid(),
        "worker_start_ticks": int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),
        "invocation_id": os.environ["INVOCATION_ID"], "sequence_tokens": TOKENS,
        "prompt_tokens": PROMPT_TOKENS, "action_tokens": OUTPUT_TOKENS,
        "source_sha256": manifest["source_sha256"], "synthetic_capacity_only": True,
        "serving_parity_qualified": False, "GRPO_update_qualified": False, "optimizer_steps": 0}
    try:
        policy = factory.make_policy(BASE)
        policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        policy, _ = factory.init_policy(policy, BASE)
        atomic_new_json(OUT / f'rank_{rank}_model_loaded_awaiting_review.json', {
            **metadata,'elapsed_load_seconds':time.monotonic()-started,
            'new_attention_forward_or_backward_executed':False})
        require_custom_backward_review(manifest)
        if any(p.dtype != torch.bfloat16 for p in policy.parameters()):
            raise RuntimeError("Actual base or adapter dtype differs from BF16")
        policy.train()
        before = old.frozen_base_fingerprints(policy)
        ids, positions = diagnostic_inputs(policy.config, torch.device('cuda',rank))
        torch.cuda.reset_peak_memory_stats(rank)
        torch.cuda.synchronize(rank)
        forward_started = time.monotonic()
        atomic_new_json(OUT / f'rank_{rank}_before_backward.json', {**metadata,'elapsed_load_seconds':forward_started-started})
        def phase_callback(phase, loss):
            torch.cuda.synchronize(rank)
            atomic_new_json(OUT / f'rank_{rank}_{phase}.json', {**metadata,
                'phase':phase,'loss':loss,'elapsed_seconds':time.monotonic()-started,
                'elapsed_cycle_seconds':time.monotonic()-forward_started,
                'cuda_allocated_bytes':torch.cuda.memory_allocated(rank),
                'cuda_reserved_bytes':torch.cuda.memory_reserved(rank),
                'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank)})
        loss = forward_backward(policy,ids,positions,phase_callback)
        torch.cuda.synchronize(rank)
        gradients = gradient_audit(policy)
        old.assert_frozen_base(policy)
        if old.frozen_base_fingerprints(policy) != before:
            raise RuntimeError("Frozen base sentinels changed during synthetic backward")
        atomic_new_json(OUT / f'rank_{rank}_result.json', {**metadata,'status':'synthetic_capacity_backward_pass',
            'loss':loss,'gradients':gradients,'backward_cycle_seconds':time.monotonic()-forward_started,
            'elapsed_total_seconds':time.monotonic()-started,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(rank),
            'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
    except Exception:
        atomic_new_json(OUT / f'rank_{rank}_failure.json', {**metadata,'status':'diagnostic_failed',
            'error':traceback.format_exc(limit=40),'elapsed_seconds':time.monotonic()-started,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(rank),
            'peak_cuda_reserved_bytes':torch.cuda.max_memory_reserved(rank)})
        raise
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run',action='store_true')
    args = parser.parse_args()
    if args.dry_run:
        policy = factory.make_policy(BASE)
        print(json.dumps({'sequence_tokens':TOKENS,'prompt_tokens':PROMPT_TOKENS,'action_tokens':OUTPUT_TOKENS,
            'base_parameter_dtype':str(next(policy.parameters()).dtype),'all_parameters_meta':all(p.is_meta for p in policy.parameters()),
            'synthetic_capacity_only':True,'CUDA_initialized':torch.cuda.is_initialized(),'optimizer_steps':0}))
    else:
        run()


if __name__ == '__main__':
    main()
