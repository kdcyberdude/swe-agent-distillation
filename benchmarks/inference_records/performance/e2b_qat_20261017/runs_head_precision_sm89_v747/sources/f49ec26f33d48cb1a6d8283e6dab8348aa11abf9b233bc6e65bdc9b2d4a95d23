"""Observe the target head; qualify native FP32 output without changing generation."""
import json
from pathlib import Path

import torch

from inference_adk_qat_head_precision import fingerprint, head_dtype, no_worse, score
from inference_adk_qat_mtp_query5_worker import MtpQuery5WorkerExtension


class HeadCaptureWorkerExtension(MtpQuery5WorkerExtension):
    def install_head_capture(self, directory):
        from safetensors.torch import save_file
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        matches = [(name, module) for name, module in self.model_runner.get_model().named_modules()
                   if isinstance(module, LogitsProcessor)]
        assert len(matches) == 1
        name, processor = matches[0]
        assert processor.head_dtype == torch.bfloat16 and processor.soft_cap == 30. and processor.scale == 1.
        self._native_head_dtype = processor.head_dtype
        self._head_processor = processor
        self._draft_head_processors = [(name, module) for name, module in
            self.model_runner.speculator.model.named_modules() if isinstance(module, LogitsProcessor)]
        assert len(self._draft_head_processors) == 1
        assert all(module is not processor for _, module in self._draft_head_processors)
        self._draft_head_dtypes = {name: str(module.head_dtype) for name, module in self._draft_head_processors}
        capture_directory = Path(directory)
        capture_directory.mkdir()
        self._head_frames = {}
        self._head_tag = None
        self._head_calls = 0

        def receive(module, args, output):
            if self._head_tag is None:
                return
            self._head_calls += 1
            if self._head_tag in self._head_frames:
                return
            assert len(args) in (2, 3) and (len(args) == 2 or args[2] is None)
            head, hidden = args[:2]
            assert hidden.is_cuda and output.is_cuda and head.weight.is_cuda
            assert hidden.dtype == output.dtype == head.weight.dtype == torch.bfloat16
            assert tuple(hidden.shape) == (1, 1536) and tuple(output.shape) == (1, 262144)
            assert tuple(head.weight.shape) == (262144, 1536)
            self._head_weights = head
            self._head_frames[self._head_tag] = dict(
                hidden=hidden.detach().to(device='cpu', copy=True).contiguous(),
                native_logits=output.detach().to(device='cpu', copy=True).contiguous())
            path = capture_directory / (self._head_tag + '.safetensors')
            assert not path.exists()
            save_file(self._head_frames[self._head_tag], path)
            # Returning None preserves the original forward output object.

        self._head_hook = processor.register_forward_hook(receive)
        return dict(installed=True, module=name, head_dtype=str(processor.head_dtype),
                    soft_cap=processor.soft_cap, scale=processor.scale, target_only=True,
                    draft_head_dtypes=self._draft_head_dtypes)

    def begin_head_capture(self, tag):
        assert tag in ('case0', 'case1', 'case2') and self._head_tag is None and tag not in self._head_frames
        assert len(self._head_frames) < 3
        self._head_tag, self._head_calls = tag, 0
        return dict(enabled=True, tag=tag)

    def end_head_capture(self, selected_token):
        tag = self._head_tag
        self._head_tag = None
        assert tag in self._head_frames and self._head_calls > 0
        logits = self._head_frames[tag]['native_logits']
        assert type(selected_token) is int and 0 <= selected_token < logits.shape[-1]
        assert float(logits[0, selected_token]) == float(logits.max())
        return dict(tag=tag, target_head_calls=self._head_calls, captured_rows=1,
                    original_head_dtype=str(self._head_processor.head_dtype))

    def evaluate_head_precision(self, directory, timing_admitted):
        from safetensors import safe_open
        from safetensors.torch import save_file
        from inference_adk_qat_projection_probe import timing
        assert type(timing_admitted) is bool and self._head_tag is None and len(self._head_frames) == 3
        self._head_hook.remove()
        processor, head = self._head_processor, self._head_weights
        assert processor.head_dtype == self._native_head_dtype and head.weight.dtype == torch.bfloat16
        output = Path(directory)
        output.mkdir()
        tags = list(self._head_frames)
        tensors = {f'case{index}.{key}': value for index, tag in enumerate(tags)
                   for key, value in self._head_frames[tag].items()}
        save_file(tensors, output / 'actual_head_inputs.safetensors')
        hidden = torch.cat([self._head_frames[tag]['hidden'] for tag in tags])
        input_sha = fingerprint(hidden)
        weight = head.weight.detach().to(device='cpu', copy=True).contiguous()
        weight_sha = fingerprint(weight)
        with safe_open('/model/model.safetensors', framework='pt', device='cpu') as file:
            stored = file.get_tensor('model.language_model.embed_tokens.weight')
            assert stored.dtype == torch.bfloat16 and fingerprint(stored) == weight_sha
        del stored
        pointer = head.weight.data_ptr()
        flags = {name: getattr(torch.backends.cuda.matmul, name) for name in
                 ('allow_tf32', 'allow_bf16_reduced_precision_reduction', 'allow_fp16_reduced_precision_reduction')}
        with torch.inference_mode():
            reference_raw = torch.mm(hidden.double(), weight.double().t())
            reference_post = torch.tanh(reference_raw / processor.soft_cap) * processor.soft_cap * processor.scale
            del weight
            saved = dict(FP64_projection=reference_raw, FP64_softcapped=reference_post)
            reports, outputs = [], {}
            layouts = [(f'M1_case{index}', index, index + 1) for index in range(3)] + [('M3', 0, 3)]
            for name, start, stop in layouts:
                x = hidden[start:stop].cuda()
                raw, post = {}, {}
                for label, dtype in [('native_before', self._native_head_dtype), ('FP32', torch.float32), ('native_after', self._native_head_dtype)]:
                    with head_dtype(processor, dtype):
                        raw_value = processor._apply_head(head, x, None)
                        post_value = processor(head, x)
                    expected = torch.float32 if label == 'FP32' else torch.bfloat16
                    assert raw_value.dtype == post_value.dtype == expected
                    raw[label] = raw_value.detach().cpu()
                    post[label] = post_value.detach().cpu()
                    saved[name + '.' + label + '.raw'] = raw[label]
                    saved[name + '.' + label + '.post'] = post[label]
                del raw_value, post_value
                raw_errors = {key: score(reference_raw[start:stop], value) for key, value in raw.items()}
                post_errors = {key: score(reference_post[start:stop], value) for key, value in post.items()}
                passed = all(errors['FP32']['FP32_tolerance_passed'] and
                    no_worse(errors['FP32'], errors['native_before'], errors['native_after'])
                    for errors in (raw_errors, post_errors))
                row = dict(layout=name, passed=passed, projection_errors=raw_errors, softcap_errors=post_errors,
                    native_before_after_equal=torch.equal(raw['native_before'], raw['native_after']) and
                                              torch.equal(post['native_before'], post['native_after']),
                    native_replay_matches_captured=all(torch.equal(post['native_before'][i - start:i - start + 1],
                        self._head_frames[tags[i]]['native_logits']) for i in range(start, stop)))
                reports.append(row)
                with (output / 'cases.jsonl').open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                outputs[name] = x
            save_file(saved, output / 'head_FP64_and_outputs.safetensors')
            gates_passed = all(row['passed'] for row in reports)
            torch.cuda.synchronize()
            baseline_allocated = torch.cuda.memory_allocated()
            baseline_reserved = torch.cuda.memory_reserved()
            torch.cuda.reset_peak_memory_stats()
            timings = {}
            if gates_passed and timing_admitted:
                flush = torch.empty(256 * 2**20, dtype=torch.uint8, device='cuda')
                for name, x in outputs.items():
                    def native():
                        assert processor.head_dtype == self._native_head_dtype
                        return processor(head, x)
                    def fp32():
                        with head_dtype(processor, torch.float32):
                            return processor(head, x)
                    timings[name] = timing(dict(native_BF16=native, native_FP32_output=fp32), flush)
                del flush
            peak_delta = torch.cuda.max_memory_allocated() - baseline_allocated
            assert processor.head_dtype == self._native_head_dtype and head.weight.data_ptr() == pointer
            assert {name: str(module.head_dtype) for name, module in self._draft_head_processors} == self._draft_head_dtypes
            assert head.weight.dtype == torch.bfloat16 and fingerprint(head.weight) == weight_sha
            assert fingerprint(hidden) == input_sha
            assert {name: getattr(torch.backends.cuda.matmul, name) for name in flags} == flags
        result = dict(passed=gates_passed and peak_delta <= 512 * 2**20, mathematical_gates_passed=gates_passed,
            capture_tags=tags, checkpoint_embedding_sha256=weight_sha, hidden_sha256=input_sha,
            rows=3, vocabulary=262144, original_operands_dtype='torch.bfloat16',
            candidate_output_dtype='torch.float32', FP64_all_vocabulary=True,
            original_head_dtype_restored=True, target_weight_storage_unchanged=True,
            draft_head_dtypes_unchanged=self._draft_head_dtypes,
            cases=reports, timings=timings, baseline_allocated_bytes=baseline_allocated,
            baseline_reserved_bytes=baseline_reserved, extra_peak_allocated_bytes=peak_delta,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            numerical_tolerances=dict(normalized_max=2**-16, normalized_RMS=2**-18),
            original_matmul_flags=flags,
            full_model_precision_changed=False, quality_or_MFU_qualified=False)
        (output / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
        return result
