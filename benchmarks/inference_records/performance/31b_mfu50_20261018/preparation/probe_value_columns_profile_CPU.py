"""Check that the NVTX observers preserve native calls and failures, without GPUs."""
import json
from pathlib import Path
from types import SimpleNamespace as S

import torch
from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM
from vllm.model_executor.models.gemma4_mtp import Gemma4MTP
import inference_31b_mtp4_profile_worker as candidate
from inference_31b_value_columns_profile_worker import ColumnProfileWitness
from inference_31b_value_columns_worker import ColumnCPUFeedbackWitness
from inference_31b_mtp4_lanes12_cpu_feedback import TwelveLaneCPUFeedbackWitness
assert ColumnProfileWitness.gemma31b_feedback_mode is TwelveLaneCPUFeedbackWitness.gemma31b_feedback_mode
assert ColumnProfileWitness.gemma31b_value_columns_witness is ColumnCPUFeedbackWitness.gemma31b_value_columns_witness
assert ColumnProfileWitness.gemma31b_profile_witness is candidate.MTP4ProfileWitness.gemma31b_profile_witness

Path('/kaggle/working/cuda_trace').mkdir()
events = []
push, pop = torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop
torch.cuda.nvtx.range_push = lambda label: events.append(('push', label))
torch.cuda.nvtx.range_pop = lambda: events.append(('pop', None))
propose = candidate.PROPOSE
try:
    assert Gemma4ForCausalLM.compute_logits.__wrapped__ is candidate.TARGET_LOGITS
    assert Gemma4MTP.compute_logits.__wrapped__ is candidate.DRAFT_LOGITS
    for cls, shape in ((Gemma4ForCausalLM, (10, 5376)), (Gemma4MTP, (2, 1024))):
        hidden = torch.zeros(shape, dtype=torch.bfloat16)
        original = hidden.clone()
        obj = S(logits_processor=lambda head, value: value, lm_head=S(weight=torch.empty(0)),
            masked_embedding=None, _suppress_idx=None)
        grad, inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
        result = cls.compute_logits(obj, hidden)
        assert result is hidden and torch.equal(hidden, original)
        assert (torch.is_grad_enabled(), torch.is_inference_mode_enabled()) == (grad, inference)
        def fail(*args):
            raise ArithmeticError('original head failure')
        obj.logits_processor = fail
        try:
            cls.compute_logits(obj, hidden)
        except ArithmeticError as error:
            assert str(error) == 'original head failure'
        else:
            raise AssertionError('Original head failure swallowed')
    marker = object()
    calls = []
    def delegate(*args, **kwargs):
        calls.append((args, kwargs))
        return marker
    candidate.PROPOSE = delegate
    owner, value = object(), object()
    assert candidate.traced_propose(owner, value, named=value) is marker
    assert calls == [((owner, value), dict(named=value))]
    def fail(*args, **kwargs):
        raise RuntimeError('original proposal failure')
    candidate.PROPOSE = fail
    try:
        candidate.traced_propose(owner)
    except RuntimeError as error:
        assert str(error) == 'original proposal failure'
    else:
        raise AssertionError('Proposal failure swallowed')
finally:
    candidate.PROPOSE = propose
    torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop = push, pop
assert len(events) == 12 and all(events[i][0] == 'push' and events[i+1][0] == 'pop' for i in range(0, 12, 2))
assert not torch.cuda.is_initialized()
result = candidate.MTP4ProfileWitness.gemma31b_profile_witness(S(rank=5))
assert all(result[k] for k in ('target_logits_delegates', 'assistant_logits_delegates', 'propose_delegates'))
print(json.dumps(dict(CPU_only=True, GPU_devices=0, model_startups=0, native_head_delegate_cases=2,
    original_head_failure_cases=2, proposal_argument_identity_passed=True, proposal_failure_passed=True,
    six_balanced_NVTX_ranges=True, witness=result,
    scope='Observer identity/failure/mode preservation only, not head arithmetic, GPU trace coverage or performance.')))
