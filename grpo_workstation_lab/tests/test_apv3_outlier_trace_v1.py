"""CPU-only original-prefix plan, mask evidence and Gemma4 head algebra."""

from pathlib import Path
import math
import sys

import pytest
import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "adapters"))
import apv3_outlier_trace_v1 as trace


def test_exact_first_indices_and_preceding_queries():
    rows = trace.plan(1302, 183)
    assert [r["target_position"] for r in rows] == [1390, 1405, 1449, 1458]
    assert [r["query_position"] for r in rows] == [1389, 1404, 1448, 1457]
    assert [r["prefix_input_length"] for r in rows] == list(trace.PREFIX_LENGTHS)
    with pytest.raises(ValueError, match="frozen"):
        trace.plan(1301, 183)


def test_actual_mask_row_summary_rejects_future_key():
    mask = torch.zeros((1, 1, 5, 5), dtype=torch.bool)
    mask[0, 0, 3, 1:4] = True
    row = trace.mask_row(mask, 3, 5, "sliding_attention", torch)
    assert (row["allowed_first"], row["allowed_last"], row["allowed_count"]) == (1, 3, 3)
    assert row["future_allowed_count"] == 0 and len(row["row_sha256"]) == 64
    mask[0, 0, 3, 4] = True
    with pytest.raises(ValueError, match="future keys"):
        trace.mask_row(mask, 3, 5, "sliding_attention", torch)
    implicit = trace.mask_row(None, 3, 5, "full_attention", torch)
    assert implicit["representation"] == "implicit_sdpa_causal"
    with pytest.raises(ValueError, match="sliding mask"):
        trace.mask_row(None, 3, 5, "sliding_attention", torch)


def test_head_stage_matches_direct_softcapped_log_softmax():
    hidden = torch.tensor([[1.0, 2.0], [-2.0, 0.5]])
    head = torch.nn.Linear(2, 4, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0],
                                        [2.0, -1.0], [-1.0, 3.0]]))
    row = trace.head_stage(hidden, head, token_id=2, query_position=1, torch=torch)
    logits = head(hidden[1:2]).float().squeeze(0)
    capped = torch.tanh(logits / 30) * 30
    expected = torch.log_softmax(capped, -1)[2].item()
    assert math.isclose(row["selected_raw_logprob"], expected, abs_tol=1e-6)
    assert math.isclose(row["selected_post_softcap_logit"] -
                        row["full_vocab_post_softcap_logsumexp"], expected,
                        abs_tol=1e-6)


def test_proposal_code_pins_and_no_update():
    row = trace.validate_manifest()
    assert row["optimizer_step"] is False
    assert row["qualified_for_optimizer"] is False
    assert row["resource_request"]["timeout_seconds"] == 1800


def test_fake_policy_forward_captures_actual_sliding_and_full_masks():
    from torch import nn

    class Attention(nn.Module):
        def forward(self, hidden_states, *, attention_mask):
            return hidden_states

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attention()

    class Policy(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"layer_types": [
                "sliding_attention"] * 5 + ["full_attention"]})()
            self.text_model = type("Text", (), {})()
            self.text_model.layers = nn.ModuleList([Layer() for _ in range(6)])
            self.lm_head = nn.Linear(2, 8, bias=False)
        def forward(self, ids):
            length = ids.shape[1]
            q = torch.arange(length)
            full = (q[:, None] >= q[None, :]).view(1, 1, length, length)
            sliding = (full & (q[:, None] - q[None, :] < 1024))
            hidden = torch.stack((ids.float(), ids.float() / 2), -1)
            self.text_model.layers[0].self_attn(hidden_states=hidden,
                                                 attention_mask=sliding)
            self.text_model.layers[5].self_attn(hidden_states=hidden,
                                                 attention_mask=full)
            return hidden

    policy = Policy()
    ids = torch.arange(1391) % 8
    result = trace.trace_forward(policy, ids, [trace.plan(1302, 183)[0]], torch)[88]
    assert result["target_token_id"] == int(ids[1390])
    assert result["mask_rows"]["sliding_attention"]["allowed_first"] == 366
    assert result["mask_rows"]["full_attention"]["allowed_first"] == 0
    assert result["mask_rows"]["full_attention"]["allowed_last"] == 1389
