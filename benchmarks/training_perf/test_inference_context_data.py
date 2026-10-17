from benchmarks.training_perf.inference_context_data import build


class Tokenizer:
    def apply_chat_template(self, messages, **_):
        return list(range(len(messages[0]["content"]) + 10))


def test_retrieval_probe_preserves_needle_and_budget_deterministically():
    tokenizer = Tokenizer()
    a = build(tokenizer, 1024, .5, 42)
    assert a == build(tokenizer, 1024, .5, 42)
    assert a["prompt_tokens"] <= 1024
    assert a["question"].count(a["answer"].split()[-1]) == 1
    assert a["question"].count(a["target_record"]) == 2  # Ledger and question.
    assert a["distractor_records"] > 0
