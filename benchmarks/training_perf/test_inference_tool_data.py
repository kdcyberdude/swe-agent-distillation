import copy
import pytest

from benchmarks.training_perf.inference_tool_data import actor_messages, common_prefix, select_sessions


def test_actor_history_excludes_grading_fields_and_preserves_original():
    messages = [{"role": "assistant", "content": None, "extra": {"secret": 1},
                 "tool_calls": [{"function": {"name": "bash", "arguments": '{"command":"ls"}'}}]},
                {"role": "tool", "content": "a.py", "tool_call_id": "1"},
                {"role": "exit", "content": "grader"}, {"role": "user", "content": "later"}]
    original = copy.deepcopy(messages)
    clean = actor_messages(messages)
    assert messages == original
    assert len(clean) == 2 and "extra" not in clean[0]
    assert clean[0]["tool_calls"][0]["function"]["arguments"] == {"command": "ls"}
    assert common_prefix([1, 2, 3], [1, 2, 4, 5]) == 2


def test_real_session_selection_preserves_three_turns_and_output_headroom():
    def calls(lengths):
        return [{"prompt_token_ids": [0] * n, "message_index": i} for i, n in enumerate(lengths)]
    histories = {"short": calls([4090, 5000, 6000]), "long": calls([26000, 27000, 31744]),
                 "over": calls([26624, 31000, 32000])}
    result = select_sessions(histories, (4096, 26624))
    assert [r["source"] for r in result] == ["short", "long"]
    assert result[1]["turns"] is not histories["long"]
    assert result[1]["turns"][2] is histories["long"][2]
    with pytest.raises(ValueError, match="Insufficient"):
        select_sessions({"over": histories["over"]}, (26624,))
