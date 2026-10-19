"""Guarded native FP8 decode tiling, with retained common-input model audits."""
import json
import hashlib
import os
from pathlib import Path

import torch
from vllm.model_executor.layers.quantization.utils import fp8_utils
from vllm.v1.worker.gpu_worker import Worker

from inference_bench import sha, write
from inference_qwen_fp8_tiles import errors, reference, tile


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def select_tables(rows, arch):
    tables = {}
    default = tile(64, 128)
    for n, k in ((34816, 5120), (5120, 17408)):
        chosen = {}
        for m in (1, 6, 30):
            eligible = [r for r in rows if r["arch"] == arch and r["shape"] == [m, n, k]
                and r["passed"] and r["finite"] and r["native_bf16_identical"]
                and r["candidate_error"]["relative_l2"] <= .01
                and r["candidate_error"]["max_error_over_reference_rms"] <= .1
                and r["speedup"] >= 1.1]
            chosen[m] = max(eligible, key=lambda r: r["speedup"])["config"] if eligible else default
        configs = {m: chosen[min(chosen, key=lambda size: abs(size - m))] for m in range(1, 33)}
        # Native's lookup chooses its closest M key. Both sentinel values keep
        # EVERY M>32 native, including all partial and full prefill chunks.
        configs.update({33: default, 2048: default})
        for config in configs.values():
            if config != tile(config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"]):
                raise ValueError("Tile must preserve K128, stages, warps and reduction grouping")
        tables[n, k] = configs
    return tables


class QwenFp8TileWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        if (self.parallel_config.tensor_parallel_size != 1 or self.parallel_config.pipeline_parallel_size != 6
                or self.lora_config is not None or self.model_config.hf_text_config.hidden_size != 5120
                or self.model_config.hf_text_config.num_hidden_layers != 64
                or self.vllm_config.speculative_config.num_speculative_tokens != 4):
            raise ValueError("Native tiling screen requires original Qwen TP1/PP6/MTP4")
        spec = json.loads(Path(os.environ["GEMMA_QWEN_FP8_TILES_SPEC"]).read_text())
        if sha(Path(spec["results"])) != spec["results_sha256"] or sha(Path(spec["completion"])) != spec["completion_sha256"]:
            raise ValueError("Pinned operation qualification changed")
        if not json.loads(Path(spec["completion"]).read_text())["completed"]:
            raise ValueError("Operation screen is incomplete")
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        self.fp8_arch = props.major * 10 + props.minor
        if self.fp8_arch not in (89, 120):
            raise ValueError("Unqualified GPU architecture")
        self.fp8_tables = select_tables(json.loads(Path(spec["results"]).read_text()), self.fp8_arch)
        self.fp8_enabled = True
        self.fp8_inputs = {}
        self.fp8_native_loader = fp8_utils.get_w8a8_block_fp8_configs
        self.fp8_native_mm = fp8_utils.w8a8_triton_block_scaled_mm
        fp8_utils.get_w8a8_block_fp8_configs = self.fp8_configs
        fp8_utils.w8a8_triton_block_scaled_mm = self.fp8_mm
        super().load_model(load_dummy_weights=load_dummy_weights)

    def fp8_configs(self, n, k, block_n, block_k):
        if self.fp8_enabled and (n, k) in self.fp8_tables and (block_n, block_k) == (128, 128):
            if self.fp8_native_loader(n, k, block_n, block_k) is not None:
                raise ValueError("Native reference acquired an unqualified tuning configuration")
            return self.fp8_tables[n, k]
        return self.fp8_native_loader(n, k, block_n, block_k)

    def fp8_mm(self, a, weight, a_scale, weight_scale, block_size, output_dtype=torch.float16):
        m, k = a.shape
        n = weight.shape[0]
        if m <= 32 and (n, k) in self.fp8_tables:
            if (a.dtype != torch.float8_e4m3fn or weight.dtype != torch.float8_e4m3fn
                    or output_dtype != torch.bfloat16 or block_size != [128, 128]):
                raise ValueError("Preserve original FP8/block128/BF16 operation")
            key = (weight.data_ptr(), m)
            if key not in self.fp8_inputs:
                self.fp8_inputs[key] = dict(a=torch.empty_like(a), a_scale=torch.empty_like(a_scale),
                                           weight=weight, weight_scale=weight_scale)
            state = self.fp8_inputs[key]
            state["a"].copy_(a)
            state["a_scale"].copy_(a_scale)
        return self.fp8_native_mm(a, weight, a_scale, weight_scale, block_size, output_dtype)

    @torch.inference_mode()
    def fp8_report(self, directory):
        torch.cuda.synchronize()
        output = Path(directory) / f"rank{self.parallel_config.rank}"
        output.mkdir(parents=True, exist_ok=False)
        rows = []
        names = {p.data_ptr(): n for n, p in self.get_model().named_parameters()}
        weights = {}
        for index, state in enumerate(self.fp8_inputs.values()):
            a, weight, a_scale, weight_scale = (state[k] for k in ("a", "weight", "a_scale", "weight_scale"))
            self.fp8_enabled = False
            try:
                native = self.fp8_native_mm(a, weight, a_scale, weight_scale, [128, 128], torch.bfloat16)
            finally:
                self.fp8_enabled = True
            candidate = self.fp8_native_mm(a, weight, a_scale, weight_scale, [128, 128], torch.bfloat16)
            ri = torch.arange(min(a.shape[0], 8), device=a.device)
            ci = torch.tensor([0, 31, 63, 127, 128, 255, weight.shape[0] - 1], device=a.device)
            expected = reference(a, weight, a_scale, weight_scale, ri, ci)
            error = errors(candidate[ri[:, None], ci], expected)
            pointer = weight.data_ptr()
            if pointer not in weights:
                weights[pointer] = dict(parameter_name=names.get(pointer),
                    weight_shape=list(weight.shape), weight_dtype=str(weight.dtype),
                    weight_sha256=fingerprint(weight), scale_dtype=str(weight_scale.dtype),
                    scale_sha256=fingerprint(weight_scale),
                    scope="Original checkpoint/native loaded values; unnamed weights can belong to the MTP draft model.")
            input_path = output / f"input{index:04d}.pt"
            torch.save(dict(quantized_activation=a.cpu(), activation_scale=a_scale.cpu(),
                weight=weights[pointer], block_size=[128, 128], row_indices=ri.cpu(), column_indices=ci.cpu(),
                reference=expected.cpu(), native_sample=native[ri[:, None], ci].cpu(),
                candidate_sample=candidate[ri[:, None], ci].cpu()), input_path)
            represented = a.float() * a_scale.repeat_interleave(128, dim=1)
            row = dict(shape=[a.shape[0], weight.shape[0], a.shape[1]],
                input_path=input_path.name, input_sha256=sha(input_path),
                input_rms=represented.double().square().mean().sqrt().item(),
                weight=weights[pointer],
                full_native_bf16_identical=bool(torch.equal(native, candidate)),
                finite=bool(torch.isfinite(candidate).all()), candidate_error=error,
                native_error=errors(native[ri[:, None], ci], expected))
            rows.append(row)
            write(output / "results.json", rows)
            if (not row["finite"] or not row["full_native_bf16_identical"]
                    or error["relative_l2"] > .01 or error["max_error_over_reference_rms"] > .1):
                torch.save(dict(native=native.cpu(), candidate=candidate.cpu()), output / "failed_outputs.pt")
                raise ValueError("Actual model common input failed native/FP64 gate")
        if not rows:
            raise ValueError("No eligible native FP8 model calls were observed")
        write(output / "completion.json", dict(completed=True, cases=len(rows), arch=self.fp8_arch,
            scope="Last input per weight/shape, copied inside model calls and CUDA graphs. "
                  "Some shapes can retain warm-up inputs; final decoded shape contains real replay inputs. "
                  "Input tensors/scales, selected outputs/FP64 values, and loaded weight fingerprints retained. "
                  "Copy overhead is included in timings. Native arithmetic and original weights retained."))
        return dict(cases=len(rows), arch=self.fp8_arch)
