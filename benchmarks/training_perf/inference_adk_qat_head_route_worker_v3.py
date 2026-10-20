"""Observe the native target-only FP32 head without changing its arithmetic."""
from inference_adk_qat_mtp_query5_worker import MtpQuery5WorkerExtension


from inference_adk_qat_head_precision import fingerprint


def check_native_weights(head, embedding, expected):
    import torch
    assert head.dtype == embedding.dtype == torch.bfloat16 and head.shape == embedding.shape
    head_sha, embedding_sha = fingerprint(head), fingerprint(embedding)
    assert head_sha == embedding_sha == expected
    return dict(head_weight_sha256=head_sha, embedding_weight_sha256=embedding_sha,
        same_tensor_object=head is embedding, same_storage_pointer=head.data_ptr() == embedding.data_ptr())


class HeadRouteWorkerExtension(MtpQuery5WorkerExtension):
    def head_route_runtime(self, begin, expected_head_weight_sha256):
        import torch
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        assert type(begin) is bool
        assert isinstance(expected_head_weight_sha256, str) and len(expected_head_weight_sha256) == 64
        runner = self.model_runner
        root = runner.get_model()
        target = root.get_language_model() if hasattr(root, 'get_language_model') else root
        targets = [module for _, module in root.named_modules() if isinstance(module, LogitsProcessor)]
        drafts = [module for _, module in runner.speculator.model.named_modules() if isinstance(module, LogitsProcessor)]
        assert len(targets) == len(drafts) == 1 and targets[0] is not drafts[0]
        processor, draft = targets[0], drafts[0]
        config = runner.vllm_config
        import json, os
        print(json.dumps(dict(type='native_head_route_configuration', pid=os.getpid(),
            configured_head_dtype=str(config.model_config.head_dtype),
            actual_target_head_dtype=str(processor.head_dtype), actual_draft_head_dtype=str(draft.head_dtype),
            actual_head_weight_dtype=str(target.lm_head.weight.dtype),
            actual_embedding_weight_dtype=str(target.model.embed_tokens.weight.dtype),
            actual_head_aliases_embedding=target.lm_head.weight.data_ptr() == target.model.embed_tokens.weight.data_ptr(),
            root_hf_head_dtype=getattr(config.model_config.hf_config, 'head_dtype', None),
            text_hf_head_dtype=getattr(getattr(config.model_config.hf_config, 'text_config', None), 'head_dtype', None))), flush=True)
        assert config.model_config.dtype == torch.bfloat16
        assert config.model_config.hf_overrides == {'head_dtype': 'float32', 'text_config': {'head_dtype': 'float32'}}
        assert config.model_config.head_dtype == processor.head_dtype == torch.float32
        assert config.model_config.hf_config.text_config.head_dtype == 'float32'
        assert config.speculative_config.draft_model_config.head_dtype == draft.head_dtype == torch.bfloat16
        assert processor.soft_cap == 30. and processor.scale == 1.
        weight_state = check_native_weights(target.lm_head.weight, target.model.embed_tokens.weight,
                                            expected_head_weight_sha256)
        assert target.lm_head.weight.dtype == torch.bfloat16
        assert tuple(target.lm_head.weight.shape) == (262144, 1536)
        assert runner.speculator.model.lm_head.weight.dtype == torch.bfloat16
        pointers = [target.lm_head.weight.data_ptr(), runner.speculator.model.lm_head.weight.data_ptr()]
        if not hasattr(self, '_head_route_pointers'):
            self._head_route_pointers = pointers
        assert pointers == self._head_route_pointers
        if begin:
            assert getattr(self, '_head_route_hook', None) is None
            self._head_route_calls, self._head_route_frame = 0, None

            def receive(module, args, output):
                self._head_route_calls += 1
                if self._head_route_frame is not None:
                    return
                assert len(args) in (2, 3) and (len(args) == 2 or args[2] is None)
                head, hidden = args[:2]
                assert head.weight is target.lm_head.weight
                assert hidden.is_cuda and output.is_cuda and head.weight.is_cuda
                assert hidden.dtype == head.weight.dtype == torch.bfloat16 and output.dtype == torch.float32
                assert hidden.ndim == output.ndim == 2 and hidden.shape[0] == output.shape[0]
                assert hidden.shape[1] == 1536 and output.shape[1] == 262144
                assert torch.isfinite(hidden).all() and torch.isfinite(output).all()
                self._head_route_frame = dict(input_shape=list(hidden.shape), output_shape=list(output.shape),
                    hidden_dtype=str(hidden.dtype), weight_dtype=str(head.weight.dtype),
                    output_dtype=str(output.dtype), finite=True)
                # None preserves the original native output object.

            self._head_route_hook = processor.register_forward_hook(receive)
        else:
            assert getattr(self, '_head_route_hook', None) is not None
            self._head_route_hook.remove()
            self._head_route_hook = None
            assert self._head_route_calls > 0 and self._head_route_frame is not None
        return dict(passed=True, observer_active=begin, target_head_dtype=str(processor.head_dtype),
            draft_head_dtype=str(draft.head_dtype), target_dtype=str(config.model_config.dtype),
            target_head_weight_dtype=str(target.lm_head.weight.dtype),
            target_head_aliases_embedding=weight_state['same_storage_pointer'], weight_state=weight_state,
            target_only_dictionary_override=dict(config.model_config.hf_overrides),
            native_target_calls=self._head_route_calls, first_native_target_call=self._head_route_frame,
            target_and_draft_weight_storage_pointers_unchanged=True, arithmetic_replaced=False)
