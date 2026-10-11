"""Isolated masked-assistant SFT benchmark; never writes a campaign checkpoint."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "grpo_workstation_lab/adapters"), str(ROOT / "benchmarks/gpu_setup"),
               str(ROOT / "benchmarks")]
from energy import BoardEnergy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["e2b", "31b"], required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--trajectory", action="store_true", help="Keep adapters and AdamW state between measured updates")
    parser.add_argument("--export-adapters", action="store_true", help="Gather only final LoRA adapters for a common native scorer; outside measured timing")
    parser.add_argument("--quality-inputs", type=Path, help="Reserved evaluation-only fixture; initial/final common-native NLL outside training timing")
    parser.add_argument("--quality-inputs-sha256")
    parser.add_argument("--attention", choices=["eager", "sdpa"], default="eager")
    parser.add_argument("--softmax", choices=["torch", "fused", "fused_casts", "exact_backward", "exact", "padded_gemm", "recompute", "window", "window_score", "window_score_4090", "window_vjp_4090", "window_dp_4090", "window_av_4090", "window_dq_4090", "window_pointer_av_4090"], default="torch")
    parser.add_argument("--activation-storage", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--checkpoint-cache", choices=["none", "mlp_small", "mlp_half", "mlp_capacity", "mlp_window_capacity"], default="none")
    parser.add_argument("--native-prepared-cache", choices=["mirror", "gpu_only"], default="mirror")
    parser.add_argument("--native-host-input-cache", choices=["none", "layer"], default="none")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-rank", type=int)
    parser.add_argument("--profile-repetition", type=int, default=0,
                        help="Zero profiles warmup; a measured update makes the run diagnostic-only")
    parser.add_argument("--profile-shapes", action="store_true")
    parser.add_argument("--capture-attention", action="store_true")
    parser.add_argument("--capture-repetition", type=int, default=0, help="Zero captures warmup; measured captures are diagnostic-only")
    parser.add_argument("--assignment", choices=["original", "balanced"], default="original")
    parser.add_argument("--minimum-training-seconds", type=float, default=600.)
    args = parser.parse_args()
    if args.model != "e2b" or not args.trajectory or args.minimum_training_seconds != 600.:
        raise ValueError("Admitted small SFT continuous600s baseline only")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.softmax != "torch" and (args.model != "e2b" or args.attention != "eager"):
        raise ValueError("The fused softmax candidate requires E2B eager attention")
    if args.export_adapters and not args.trajectory:
        raise ValueError("Full adapter export requires continuous-update qualification")
    quality_fixture = None
    if bool(args.quality_inputs) != bool(args.quality_inputs_sha256):
        raise ValueError("Quality inputs require their pinned SHA256")
    if args.quality_inputs:
        if not args.trajectory or args.attention != "eager" or sha(args.quality_inputs) != args.quality_inputs_sha256:
            raise ValueError("Quality evaluation requires eager attention, continuous updates and the exact reserved fixture")
        from research.sft_quality_nll_v1 import validate_fixture
        quality_fixture = json.loads(args.quality_inputs.read_text())
        validate_fixture(quality_fixture)
    if args.trajectory and args.model == "31b" and (args.activation_storage != "cpu" or not 1 <= args.repeats <= 12):
        raise ValueError("31B continuous qualification requires CPU activation storage and at most twelve updates")
    if args.checkpoint_cache != "none" and (args.model != "e2b" or args.activation_storage != "gpu"):
        raise ValueError("Selective checkpointing currently targets resident E2B SFT")
    if args.native_prepared_cache != "mirror" and args.model != "31b":
        raise ValueError("Native prepared-weight cache mode requires the 31B QAT factory")
    if args.native_host_input_cache != "none" and (args.model != "31b" or args.native_prepared_cache != "gpu_only"):
        raise ValueError("Host input-layout cache requires the 31B gpu_only prepared-cache mode")
    if not 0 <= args.profile_repetition <= args.repeats or (args.profile_repetition and not args.profile):
        raise ValueError("Profile repetition must be in this run and requires --profile")
    if not 0 <= args.capture_repetition <= args.repeats or (args.capture_repetition and not args.capture_attention):
        raise ValueError("Capture repetition must be in this run and requires --capture-attention")
    if args.capture_attention and (args.model != "e2b" or args.attention != "eager"):
        raise ValueError("Attention capture requires E2B eager reference")
    started_utc = datetime.now(timezone.utc).isoformat()
    source_sha256 = sha(Path(__file__))
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    import resum_training as resum
    from flops import MatrixArithmetic

    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if args.profile_rank is not None and not 0 <= args.profile_rank < world:
        raise ValueError("Profile rank must belong to the selected world")
    uuids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(uuids) != world or not all(u.startswith("GPU-") for u in uuids):
        raise ValueError("Explicit UUID selection must match WORLD_SIZE")
    torch.set_num_threads(4)
    torch.manual_seed(7)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=15))
    energy = BoardEnergy([uuids[rank]])
    setup_start = energy.snapshot()
    data = json.loads(args.inputs.read_text())
    from varying_input import BatchSchedule, useful_attention_flops
    schedule = BatchSchedule(data)
    varying = schedule.varying
    if varying and (not args.trajectory or args.assignment != "original" or world != 6 or args.repeats < 1):
        raise ValueError("Changing-batch qualification requires six GPUs, original assignment and continuous updates")
    if args.trajectory and args.model == "31b" and any(len(e["input_ids"]) > 2048 for b in schedule.batches for e in b["examples"]):
        raise ValueError("31B continuous qualification is limited to the admitted short-context fixture")
    if quality_fixture:
        training_sources = [e["source"] for b in schedule.batches for e in b["examples"]]
        heldout_sources = [e["source"] for e in quality_fixture["examples"]]
        if any({e[key] for e in training_sources} & {e[key] for e in heldout_sources}
               for key in ("instance_id", "repo")):
            raise ValueError("Held-out quality examples must be separate from training instances and repositories")
    data = schedule.batches[0]
    order = list(range(len(data["examples"])))
    if args.assignment == "balanced":
        if args.model != "e2b" or world != 6 or len(order) != 6:
            raise ValueError("The balanced diagnostic targets the fixed E2B batch on the six training cards")
        # The three 5090s receive the longer inputs; the global loss weight is unchanged.
        longest = sorted(order, key=lambda i: len(data["examples"][i]["input_ids"]), reverse=True)
        order = [None] * 6
        for slot, example in zip([0, 1, 5, 2, 3, 4], longest):
            order[slot] = example
    examples = [data["examples"][i] for i in order[rank::world]]
    if not examples or len(data["examples"]) % world:
        raise ValueError("Fixed global microbatch count must divide the selected world size")
    device = torch.device("cuda", rank)
    checkpoint_cache = None
    native_cache = None
    if args.model == "31b":
        if world != 6 or args.attention != "eager":
            raise ValueError("The original QAT factory requires six GPUs and its original attention")
        import qat_bf16_recomputed_policy_v25 as factory
        import qat_full_update as old
        import qat_actor_native_marlin_linear_v4 as native_cache
        if args.native_prepared_cache == "gpu_only":
            native_cache.disable_native_marlin_cpu_mirror()
        if args.native_host_input_cache == "layer":
            native_cache.enable_native_marlin_cpu_input_layout_cache()
        base = ROOT / "models/gemma-4-31b-it-qat-w4a16-ct"
        policy = factory.make_policy(base)
        policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        policy, _ = factory.init_policy(policy, base)
        text, head, config = policy.text_model, policy.lm_head, policy.config
        def hidden(ids):
            return policy(ids.unsqueeze(0)).squeeze(0)
    else:
        from transformers import Gemma4ForConditionalGeneration
        base = ROOT / "models/gemma-4-E2B-it"
        model = Gemma4ForConditionalGeneration.from_pretrained(
            base, dtype=torch.bfloat16, attn_implementation=args.attention, local_files_only=True)
        text, head, config = model.model.language_model, model.lm_head, model.config.text_config

        class LoRA(torch.nn.Module):
            def __init__(self, linear):
                super().__init__()
                self.base_layer = linear
                self.lora_A = torch.nn.Linear(linear.in_features, 32, bias=False, dtype=torch.bfloat16)
                self.lora_B = torch.nn.Linear(32, linear.out_features, bias=False, dtype=torch.bfloat16)
                torch.nn.init.kaiming_uniform_(self.lora_A.weight, a=5 ** .5)
                torch.nn.init.zeros_(self.lora_B.weight)
            def forward(self, inputs):
                return self.base_layer(inputs) + self.lora_B(self.lora_A(inputs)) * 2

        model.requires_grad_(False)
        for layer in text.layers:
            for name in ("q_proj", "v_proj"):
                projection = getattr(layer.self_attn, name, None)
                if isinstance(projection, torch.nn.Linear):
                    setattr(layer.self_attn, name, LoRA(projection))
        # Retain only the language model and tied language head for text-only SFT.
        class TextPolicy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.text_model, self.lm_head = text, head
                self.config = config
            def forward(self, ids):
                return self.text_model(input_ids=ids, use_cache=False).last_hidden_state
        policy = TextPolicy().to(device)
        del model
        checkpoint_kwargs = {"use_reentrant": False}
        if args.checkpoint_cache != "none":
            from selective_checkpointing import configure
            checkpoint_kwargs["context_fn"], checkpoint_cache = configure(text, args.checkpoint_cache)
        text.gradient_checkpointing_enable(gradient_checkpointing_kwargs=checkpoint_kwargs)
        if world > 1:
            policy = DistributedDataParallel(policy, device_ids=[rank], broadcast_buffers=False)
        def hidden(ids):
            return policy(ids.unsqueeze(0)).squeeze(0)
    policy.train()
    if quality_fixture:
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        native_eager_attention = gemma.eager_attention_forward

        @contextmanager
        def common_native_attention():
            training_attention = gemma.eager_attention_forward
            gemma.eager_attention_forward = native_eager_attention
            try:
                yield
            finally:
                gemma.eager_attention_forward = training_attention
    if args.softmax != "torch":
        from fused_softmax import install
        install(native=args.softmax == "fused_casts", exact_backward=args.softmax == "exact_backward", exact=args.softmax == "exact", padded_gemm=args.softmax == "padded_gemm", recompute=args.softmax == "recompute", window=args.softmax == "window", window_score=args.softmax == "window_score", window_score_4090=args.softmax == "window_score_4090", window_vjp_4090=args.softmax == "window_vjp_4090", window_dp_4090=args.softmax == "window_dp_4090", window_av_4090=args.softmax == "window_av_4090", window_dq_4090=args.softmax == "window_dq_4090", window_pointer_av_4090=args.softmax == "window_pointer_av_4090")
    parameters = [p for p in policy.parameters() if p.requires_grad]
    if not parameters or any("lora_" not in name for name, p in policy.named_parameters() if p.requires_grad):
        raise ValueError("Only rank-32 q/v adapters may be trained")
    original = [p.detach().clone() for p in parameters]
    def adapter_digest():
        digest = hashlib.sha256()
        for p in policy.parameters():
            if p.requires_grad:
                value = p.to_local() if hasattr(p, "to_local") else p
                digest.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        return digest.hexdigest()
    initial_adapter_sha256 = adapter_digest()
    parameter_names = [name for name, p in policy.named_parameters() if p.requires_grad]
    quality = {}

    def evaluate_quality(label, optimizer):
        from research.sft_quality_nll_v1 import score_local, aggregate_nll
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize()
        began = energy.snapshot()
        records = score_local(policy, quality_fixture, hidden=hidden, head=head, config=config,
            device=device, native_context=common_native_attention, rank=rank, world_size=world,
            optimizer=optimizer, accelerator_rng_context=lambda: torch.random.fork_rng(devices=[rank]))
        torch.cuda.synchronize()
        if world > 1:
            dist.barrier()
        interval = energy.interval(began, energy.snapshot())
        items = [None] * world
        if world > 1:
            dist.all_gather_object(items, {"rank": rank, "records": records, "energy": interval})
        else:
            items = [{"rank": rank, "records": records, "energy": interval}]
        if rank == 0:
            quality[label] = {"score": aggregate_nll([r for item in items for r in item["records"]],
                                                     quality_fixture, world_size=world),
                              "per_rank": items, "inputs_sha256": args.quality_inputs_sha256,
                              "scope": "Common-native teacher-forced NLL; evaluation time/energy excluded from training loop"}
            (args.output / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
            print(json.dumps({"event": "heldout", "checkpoint": label,
                              "nll": quality[label]["score"]["nll"]}), flush=True)
    torch.cuda.synchronize()
    setup_energy = energy.interval(setup_start, energy.snapshot())
    print(json.dumps({"event": "loaded", "rank": rank, "model": args.model,
                      "setup_seconds": setup_energy["seconds"]}), flush=True)
    rows, arithmetic = [], MatrixArithmetic()
    restore_attention = None
    if args.capture_attention and args.capture_repetition == 0 and (args.profile_rank is None or rank == args.profile_rank):
        if args.model != "e2b" or args.attention != "eager":
            raise ValueError("Attention capture requires E2B eager reference")
        from attention_capture import install
        restore_attention = install(args.output / f"rank{rank}-components", arithmetic)
    tensors = [(torch.tensor(e["input_ids"], device=device),
                torch.arange(e["loss_start"], len(e["input_ids"]), device=device)) for e in examples]
    batch_tensors = [tensors]
    if varying:
        for batch in schedule.batches[1:]:
            batch_tensors.append([(torch.tensor(e["input_ids"], device=device),
                torch.arange(e["loss_start"], len(e["input_ids"]), device=device)) for e in batch["examples"][rank::world]])
    batch_attention_flops = [useful_attention_flops([len(ids) for ids, _ in ts], config,
        [layer.self_attn.head_dim for layer in text.layers]) for ts in batch_tensors] if varying else []
    useful_linear_flops = 0
    def count_linear(module, inputs, output):
        nonlocal useful_linear_flops
        if arithmetic.phase == "forward":
            x = inputs[0]
            forward = 2 * (x.numel() // module.in_features) * module.in_features * module.out_features
            useful_linear_flops += forward * (1 + int(x.requires_grad) + int(module.weight.requires_grad))
    hooks = [m.register_forward_hook(count_linear) for m in policy.modules()
             if isinstance(m, torch.nn.Linear)] if args.model == "e2b" or varying else []
    measured_loop_start = None
    for repetition in range(args.repeats + 1):
        batch_index = schedule.index(repetition)
        data, tensors = schedule.batches[batch_index], batch_tensors[batch_index]
        if varying:
            useful_linear_flops = 0
        reset = not args.trajectory or repetition <= 1
        if reset:
            with torch.no_grad():
                for p, initial in zip(parameters, original):
                    p.copy_(initial)
            optimizer = torch.optim.AdamW(parameters, lr=1e-5)
        optimizer.zero_grad(set_to_none=True)
        policy.zero_grad(set_to_none=True)
        if (reset and adapter_digest() != initial_adapter_sha256) or any(p.grad is not None for p in policy.parameters()):
            raise RuntimeError("Reset must restore identical adapters; every update must clear all gradients")
        if quality_fixture and repetition == 1:
            evaluate_quality("initial", optimizer)
        if args.capture_attention and repetition == args.capture_repetition and repetition > 0 and (args.profile_rank is None or rank == args.profile_rank):
            from attention_capture import install
            arithmetic.capture_context = {"source_repetition": repetition, "source_batch_index": batch_index,
                "source_batch_sha256": schedule.hashes[batch_index], "source_preupdate_adapter_sha256": adapter_digest(),
                "scope": "Actual continuous measured-update native forward and upstream gradient; capture is diagnostic-only; isolated KV reference gradients must be recomputed"}
            restore_attention = install(args.output / f"rank{rank}-components", arithmetic)
        if world > 1:
            dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        phases, losses = {"forward_seconds": 0., "backward_seconds": 0.}, []
        phase_energy = {"forward": [], "backward": []}
        if repetition == 1:
            control = args.output / 'pm_sync'
            token = json.loads((control / 'config.json').read_text())['token']
            (control / f'rank{rank}.ready.json').write_text(json.dumps(dict(token=token, rank=rank, pid=os.getpid(), allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved()))+'\n')
            deadline = time.monotonic() + 60
            while not (control / 'release.json').exists():
                if time.monotonic() >= deadline:
                    raise TimeoutError('Baseline collector startup60s bound')
                time.sleep(.05)
            release = json.loads((control / 'release.json').read_text())
            if release != dict(token=token, status='ready'):
                raise ValueError('Baseline collector setup failed')
            if world > 1:
                dist.barrier()
            torch.cuda.synchronize()
        start = energy.snapshot()
        cache_before = dict(checkpoint_cache["counts"]) if checkpoint_cache else None
        if repetition == 1:
            measured_loop_start = start
        step_started_utc = datetime.now(timezone.utc).isoformat()
        observation = arithmetic.native_scope() if args.model == "31b" else arithmetic
        profiled = args.profile and repetition == args.profile_repetition and (args.profile_rank is None or rank == args.profile_rank)
        profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA], record_shapes=args.profile_shapes) if profiled else nullcontext()
        with profile as prof, observation if repetition == 0 else nullcontext():
            for ids, positions in tensors:
                arithmetic.phase = "forward"
                phase_start = energy.snapshot()
                began = time.perf_counter()
                storage = torch.autograd.graph.save_on_cpu(pin_memory=False) if args.activation_storage == "cpu" else nullcontext()
                with storage, torch.profiler.record_function("SFT/forward"):
                    states = hidden(ids)
                    logprobs = resum.selected_logprobs(states, head, ids, positions,
                        chunk_size=128, softcap=config.final_logit_softcapping)
                    # Equal global weight per supervised token, including unequal target lengths.
                    loss = -logprobs.sum() * world / data["global_target_tokens"]
                torch.cuda.synchronize()
                phases["forward_seconds"] += time.perf_counter() - began
                phase_energy["forward"].append(energy.interval(phase_start, energy.snapshot()))
                arithmetic.phase = "backward"
                phase_start = energy.snapshot()
                began = time.perf_counter()
                with torch.profiler.record_function("SFT/backward"):
                    loss.backward()
                torch.cuda.synchronize()
                phases["backward_seconds"] += time.perf_counter() - began
                phase_energy["backward"].append(energy.interval(phase_start, energy.snapshot()))
                losses.append(float(loss.detach()))
        if profiled:
            prof.export_chrome_trace(str(args.output / f"rank{rank}.trace.json"))
            (args.output / f"rank{rank}.profile.txt").write_text(prof.key_averages().table(
                sort_by="self_cuda_time_total", row_limit=35))
        gradient_start = time.perf_counter()
        gradients = hashlib.sha256()
        norm_squared = torch.zeros((), dtype=torch.float64, device=device)
        saved_gradients = {}
        nonzero_a_gradients = 0
        for index, p in enumerate(parameters):
            if p.grad is None:
                raise RuntimeError("Missing adapter gradient")
            g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            if not torch.isfinite(g).all():
                raise RuntimeError("Nonfinite adapter gradient")
            if args.trajectory and "lora_A" in parameter_names[index] and bool(g.ne(0).any()):
                nonzero_a_gradients += 1
            gradients.update(g.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            if repetition == 1:
                saved_gradients[f"parameter_{index}"] = g.detach().cpu().contiguous()
            norm_squared += g.double().square().sum()
        if args.model == "31b":
            dist.all_reduce(norm_squared)
            old.assert_frozen_base(policy)
        elif any(p.grad is not None for p in policy.parameters() if not p.requires_grad):
            raise RuntimeError("Frozen base acquired a gradient")
        norm = float(norm_squared.sqrt())
        if not 0 < norm < float("inf"):
            raise RuntimeError("Expected a finite nonzero adapter gradient")
        if args.trajectory and repetition >= 2 and not nonzero_a_gradients:
            raise RuntimeError("Continuous updates must exercise nonzero LoRA A gradients")
        with torch.no_grad():
            for p in parameters:
                p.grad.mul_(min(1., 1. / norm))
        phases["gradient_validation_clip_seconds"] = time.perf_counter() - gradient_start
        began = time.perf_counter()
        with torch.profiler.record_function("SFT/optimizer"):
            optimizer.step()
        torch.cuda.synchronize()
        phases["optimizer_seconds"] = time.perf_counter() - began
        began = time.perf_counter()
        if world > 1:
            dist.barrier()
            torch.cuda.synchronize()
        phases["final_sync_wait_seconds"] = time.perf_counter() - began
        stop = energy.snapshot()
        board = energy.interval(start, stop)
        observed_optimizer_step = int(optimizer.state[parameters[0]]["step"])
        if observed_optimizer_step != (repetition if args.trajectory and repetition > 0 else 1):
            raise RuntimeError("Optimizer update count differs from the selected state protocol")
        row = {"repetition": repetition, "warmup": repetition == 0, "profiled": profiled, **phases,
               "start_monotonic_seconds": start["monotonic_seconds"], "stop_monotonic_seconds": stop["monotonic_seconds"],
               "started_utc": step_started_utc, "ended_utc": datetime.now(timezone.utc).isoformat(),
               "step_seconds": sum(phases.values()), "instrumented_window_seconds": board["seconds"],
               "input_tokens": sum(len(ids) for ids, _ in tensors),
               "target_tokens": sum(len(pos) for _, pos in tensors),
               "global_loss_contribution": sum(losses) / world,
               "gradient_sha256": gradients.hexdigest(), "adapter_grad_norm": norm,
               "optimizer_step": observed_optimizer_step, "nonzero_lora_a_gradient_count": nonzero_a_gradients,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "energy": board,
               "phase_energy": phase_energy}
        if native_cache:
            row["native_prepared_cache_observation"] = native_cache.cache_readout()
        if varying:
            row.update(batch_index=batch_index, batch_sha256=schedule.hashes[batch_index],
                global_input_tokens=data["global_input_tokens"], global_target_tokens=data["global_target_tokens"],
                useful_linear_head_lora_ple_flops=useful_linear_flops,
                algorithmic_attention_forward_and_backward_flops_estimate=batch_attention_flops[batch_index],
                useful_model_training_flops_estimate=useful_linear_flops + batch_attention_flops[batch_index])
        rows.append(row)
        if checkpoint_cache:
            row["checkpoint_cache_observation"] = {k: v - cache_before[k] for k, v in checkpoint_cache["counts"].items()}
            if not row["checkpoint_cache_observation"]["saved_calls"] or not row["checkpoint_cache_observation"]["reused_calls"]:
                raise RuntimeError("Selective checkpoint policy did not save and reuse MLP outputs")
        if saved_gradients:
            from safetensors.torch import save_file
            save_file(saved_gradients, str(args.output / f"rank{rank}.gradients.safetensors"))
        if repetition == 0:
            if not varying:
                for hook in hooks:
                    hook.remove()
        if repetition == args.capture_repetition and restore_attention:
            restore_attention()
        (args.output / f"rank{rank}.json").write_text(json.dumps({"rank": rank, "rows": rows}, indent=2) + "\n")
        print(json.dumps({"event": "step", "rank": rank, "model": args.model,
                          "repetition": repetition, "step_seconds": row["step_seconds"], "loss": sum(losses)}), flush=True)
        if repetition > 0:
            finished = torch.tensor([int(rank == 0 and stop['monotonic_seconds'] - measured_loop_start['monotonic_seconds'] >= args.minimum_training_seconds)], device=device, dtype=torch.int32)
            if world > 1:
                dist.broadcast(finished, src=0)
            if bool(finished.item()):
                args.repeats = repetition
                break
    if not measured_loop_start or stop['monotonic_seconds'] - measured_loop_start['monotonic_seconds'] < 600:
        raise RuntimeError('Baseline ended before600 productive seconds')
    if varying:
        for hook in hooks:
            hook.remove()
    if quality_fixture:
        evaluate_quality(f"update{args.repeats}", optimizer)
    unwrapped = policy.module if hasattr(policy, "module") else policy
    if args.trajectory:
        from training_state import export_training_state
        export_training_state(parameters, parameter_names, optimizer, args.output, rank,
                              gather_adapters=args.export_adapters)
    if varying:
        tensors = batch_tensors[0]
        useful_linear_flops = rows[0]["useful_linear_head_lora_ple_flops"]
    report = {"rank": rank, "rows": rows, "setup_energy": setup_energy,
              "measured_loop_energy": energy.interval(measured_loop_start, stop),
              "initial_adapter_sha256": initial_adapter_sha256, "parameter_names": parameter_names,
              "arithmetic": arithmetic.report(unwrapped, len(tensors[0][0]))}
    if checkpoint_cache:
        report["checkpoint_cache"] = checkpoint_cache
    # The current counter's attention geometry is only qualified for the 31B factory.
    if args.model == "e2b":
        attention_flops = 0
        for ids, _ in tensors:
            tokens = len(ids)
            for index, layer in enumerate(text.layers):
                window = min(tokens, config.sliding_window) if config.layer_types[index] == "sliding_attention" else tokens
                pairs = window * (window + 1) // 2 + max(0, tokens - window) * window
                attention_flops += (10 if index == 0 else 12) * config.num_attention_heads * layer.self_attn.head_dim * pairs
        report["arithmetic"]["useful_model_training_flops_estimate"] = useful_linear_flops + attention_flops
        report["arithmetic"]["useful_linear_head_lora_ple_flops"] = useful_linear_flops
        report["arithmetic"]["algorithmic_attention_forward_and_backward_flops_estimate"] = attention_flops
        report["arithmetic"]["scope"] = "Estimated useful dense BF16-equivalent work: observed Linear input/weight VJPs including PLE plus causal/window attention; excludes recomputation, softmax, norms and optimizer"
        report["arithmetic"]["assumptions"] = [a for a in report["arithmetic"]["assumptions"]
            if "omits custom attention replay/padding" not in a]
        report["arithmetic"]["assumptions"].append("E2B executed covered work includes observed ATen matrix shapes, packed QK/dP padding and checkpoint replay; it excludes custom CUDA scalar work and is not hardware instruction counting")
        report["arithmetic"]["assumptions"].append("E2B linear hooks exclude attention BMMs to prevent double counting; shared KV projection work is counted only where executed; first-layer frozen K gradient omitted")
    if varying:
        report["arithmetic"] = {"useful_model_training_flops_estimate": None,
            "executed_covered_matrix_flops": None,
            "scope": "Useful work is estimated per update in rows; covered matrix observation is first-batch warmup only",
            "warmup_first_batch": {"batch_index": 0, "batch_sha256": schedule.hashes[0], "arithmetic": report["arithmetic"]}}
    gathered = [None] * world
    if world > 1:
        dist.all_gather_object(gathered, report)
    else:
        gathered = [report]
    if rank == 0:
        result = {"workload": "SFT", "measurement_scope": ("fixed external masked-assistant global batch; continuous AdamW updates after separate warmup" if args.trajectory else "fixed external masked-assistant global batch; one AdamW step per repeat from identical adapters"),
                  "trajectory": args.trajectory,
                  "full_adapter_export": args.export_adapters,
                  "profiled_repetition": args.profile_repetition if args.profile else None,
                  "diagnostic_timing": bool((args.profile and args.profile_repetition > 0) or (args.capture_attention and args.capture_repetition > 0)),
                  "model": args.model, "model_path": str(base), "model_config_sha256": sha(base / "config.json"),
                  "started_utc": started_utc, "uuids": uuids,
                  "world_size": world, "lora_rank": 32, "lora_alpha": 64,
                  "precision": "QAT W4 forward/BF16 VJP" if args.model == "31b" else "BF16",
                  "torch": torch.__version__, "transformers": __import__("transformers").__version__,
                  "attention": args.attention, "activation_storage": args.activation_storage,
                  "checkpoint_cache": args.checkpoint_cache,
                  "native_prepared_cache": args.native_prepared_cache if native_cache else None,
                  "native_host_input_cache": args.native_host_input_cache if native_cache else None,
                  "softmax": args.softmax,
                  "assignment": args.assignment, "example_order": order,
                  "inputs_sha256": sha(args.inputs), "source_sha256": source_sha256,
                  "campaign_mutations": 0, "per_rank": gathered,
                  "quality": "finite nonzero adapter gradients; frozen base excluded from optimizer; not a model quality evaluation",
                  "aggregate": []}
        if quality_fixture:
            result["heldout_quality"] = quality
            result["quality"] = "Common-native teacher-forced held-out NLL at initial/final adapters; finite gradient diagnostics retained; no repair/convergence claim"
        if args.capture_attention:
            result["captured_repetition"] = args.capture_repetition
        if varying:
            result["measurement_scope"] = schedule.scope(args.repeats)
            result["input_schedule_format"] = "sft_varying_batches_v1"
            result["input_helper_sha256"] = sha(Path(__file__).with_name("varying_input.py"))
        with (base / "model.safetensors").open("rb") as file:
            header_size = int.from_bytes(file.read(8), "little")
            result["checkpoint_header_sha256"] = hashlib.sha256(file.read(header_size)).hexdigest()
        result["checkpoint_bytes"] = (base / "model.safetensors").stat().st_size
        if args.model == "e2b":
            result["huggingface_revision"] = (base / ".cache/huggingface/download/model.safetensors.metadata").read_text().splitlines()[0]
        nominal_flops = sum((209.5 if "5090" in torch.cuda.get_device_properties(i).name else 165.2) * 1e12 for i in range(world))
        useful_flops = None if varying else sum(r["arithmetic"]["useful_model_training_flops_estimate"] for r in gathered)
        result["useful_model_training_flops_estimate"] = useful_flops
        loop_seconds = max(r["measured_loop_energy"]["seconds"] for r in gathered)
        loop_joules = sum(r["measured_loop_energy"]["joules"] for r in gathered) if all(r["measured_loop_energy"]["joules"] is not None for r in gathered) else None
        loop_tokens = schedule.totals(args.repeats)
        result["measured_loop"] = {"updates": args.repeats, "seconds": loop_seconds,
            "mean_update_seconds": loop_seconds / args.repeats,
            "input_tokens_per_second": loop_tokens["global_input_tokens"] / loop_seconds,
            "joules": loop_joules, "scope": "Measured update sequence including inter-update checks; excludes setup, warmup and final state export"}
        if varying:
            loop_work = sum(row["useful_model_training_flops_estimate"] for r in gathered for row in r["rows"][1:])
            result["measured_loop"].update(input_tokens=loop_tokens["global_input_tokens"],
                target_tokens=loop_tokens["global_target_tokens"],
                target_tokens_per_second=loop_tokens["global_target_tokens"] / loop_seconds,
                input_tokens_per_joule=loop_tokens["global_input_tokens"] / loop_joules if loop_joules else None,
                useful_model_training_flops_estimate_total=loop_work,
                estimated_useful_tflops=loop_work / loop_seconds / 1e12,
                estimated_mfu_pct_of_nominal_dense_bf16=100 * loop_work / loop_seconds / nominal_flops)
        for rep in range(1, args.repeats + 1):
            rr = [r["rows"][rep] for r in gathered]
            if varying:
                data = schedule.batches[schedule.index(rep)]
                useful_flops = sum(r["useful_model_training_flops_estimate"] for r in rr)
            seconds = max(r["step_seconds"] for r in rr)
            joules = sum(r["energy"]["joules"] for r in rr) if all(r["energy"]["joules"] is not None for r in rr) else None
            result["aggregate"].append({"repetition": rep, "step_seconds": seconds,
                "input_tokens_per_second": data["global_input_tokens"] / seconds,
                "target_tokens_per_second": data["global_target_tokens"] / seconds,
                "loss": sum(r["global_loss_contribution"] for r in rr), "joules": joules,
                "input_tokens_per_joule": data["global_input_tokens"] / joules if joules else None,
                "estimated_useful_tflops": useful_flops / seconds / 1e12,
                "estimated_mfu_pct_of_nominal_dense_bf16": 100 * useful_flops / seconds / nominal_flops})
            if varying:
                result["aggregate"][-1].update(batch_index=schedule.index(rep), batch_sha256=schedule.hashes[schedule.index(rep)],
                    input_tokens=data["global_input_tokens"], target_tokens=data["global_target_tokens"],
                    useful_model_training_flops_estimate=useful_flops)
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
