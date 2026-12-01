"""Deterministic CPU checks of the on-policy distillation loss, masks, alignment and resume."""
from collections import Counter
import copy
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
torch = pytest.importorskip('torch')

import align
import records
from loss import merge_stats, reference_loss, span_terms
from run import Sampler

MODELS = Path('/alex/gemma_swe_artifacts/models')
needs_tokenizers = pytest.mark.skipif(not (MODELS / 'Inkling-2-Mini/tokenizer.json').exists(),
                                      reason='local teacher/student tokenizers not present')


# ---------------------------------------------------------------- loss

def test_single_token_spans_are_the_printed_sampled_token_loss():
    torch.manual_seed(0)
    student = torch.randn(7, dtype=torch.double).mul(.3).sub(1).requires_grad_(True)
    behavior = student.detach() + torch.randn(7, dtype=torch.double) * .05
    teacher = torch.randn(7, dtype=torch.double).sub(1)
    span, weight = torch.arange(7), torch.ones(7)
    coefficient, stats = span_terms(student, behavior, span, teacher, weight, (0.8, 1.2))
    (coefficient.double() * student).sum().backward()
    ours = student.grad.clone()
    student.grad = None
    printed = reference_loss(student, behavior, span, teacher, weight)
    printed.backward()
    assert torch.allclose(ours, student.grad, atol=1e-6)
    # loss_i = -ratio_i * A_i with A detached and the ratio differentiable.
    ratio, advantage = (student - behavior).exp().detach(), teacher - student.detach()
    assert torch.allclose(student.grad, -(ratio * advantage), atol=1e-12)
    assert stats['loss_sum'] == pytest.approx(printed.item()) and stats['tokens'] == 7


def test_expected_gradient_is_the_reverse_kl_gradient():
    """Summed over every possible sample, the sampled-token gradient is exactly grad KL(p || q)."""
    logits = torch.tensor([0.2, -1.0, 0.7, 0.1], dtype=torch.double, requires_grad=True)
    teacher = torch.tensor([1.5, 0.0, -2.0, 0.3], dtype=torch.double).log_softmax(0)
    logp = logits.log_softmax(0)
    kl = (logp.exp() * (logp - teacher)).sum()
    exact, = torch.autograd.grad(kl, logits)
    expected = torch.zeros(4, dtype=torch.double)
    for y in range(4):
        sample = logits.log_softmax(0)[y:y + 1]
        coefficient, _ = span_terms(sample, sample.detach(), torch.zeros(1, dtype=torch.long),
                                    teacher[y:y + 1], torch.ones(1), None)
        gradient, = torch.autograd.grad((coefficient.double() * sample).sum(), logits)
        expected += logp[y].exp().detach() * gradient
    assert torch.allclose(expected, exact, atol=1e-6)
    assert exact[2] > 0 and exact[0] < 0  # Descent lowers the token the teacher dislikes, raises its favourite.


def test_expected_span_gradient_is_the_span_reverse_kl_gradient():
    """A two-token student span against one teacher event: exact over all 9 outcomes."""
    first = torch.tensor([0.3, -0.2, 0.5], dtype=torch.double, requires_grad=True)
    second = torch.tensor([[0.1, 0.4, -0.3], [0.0, -1.0, 0.6], [0.9, 0.2, -0.5]], dtype=torch.double, requires_grad=True)
    teacher = torch.randn(9, dtype=torch.double, generator=torch.Generator().manual_seed(3)).log_softmax(0).view(3, 3)
    joint = first.log_softmax(0)[:, None] + second.log_softmax(1)
    kl = (joint.exp() * (joint - teacher)).sum()
    exact = torch.autograd.grad(kl, (first, second))
    expected = [torch.zeros_like(first), torch.zeros_like(second)]
    for a in range(3):
        for b in range(3):
            tokens = torch.stack([first.log_softmax(0)[a], second.log_softmax(1)[a, b]])
            coefficient, stats = span_terms(tokens, tokens.detach(), torch.zeros(2, dtype=torch.long),
                                            teacher[a, b].view(1), torch.ones(1), None)
            gradients = torch.autograd.grad((coefficient.double() * tokens).sum(), (first, second))
            for total, gradient in zip(expected, gradients):
                total += joint[a, b].exp().detach() * gradient
            assert stats['multi_token_spans'] == 1 and stats['tokens'] == 2
    assert all(torch.allclose(e, x, atol=1e-6) for e, x in zip(expected, exact))


def test_ratio_clip_bounds_the_weight_and_teacher_is_detached():
    student = torch.tensor([-1.0, -1.0], dtype=torch.double, requires_grad=True)
    behavior = torch.tensor([-2.0, -1.0], dtype=torch.double)  # ratio e^1 and 1
    teacher = torch.tensor([-0.5, -0.5], dtype=torch.double, requires_grad=True)
    coefficient, stats = span_terms(student, behavior, torch.arange(2), teacher, torch.ones(2), (0.8, 1.2))
    assert coefficient.tolist() == pytest.approx([-1.2 * 0.5, -0.5])
    assert stats['ratio_clipped'] == 1 and stats['ratio_max'] == pytest.approx(2.718281828)
    reference_loss(student, behavior, torch.arange(2), teacher, torch.ones(2)).backward()
    assert teacher.grad is None or not teacher.grad.abs().sum()
    masked, stats = span_terms(student, behavior, torch.arange(2), teacher, torch.tensor([0., 1.]), (0.8, 1.2))
    assert masked[0] == 0 and stats['tokens'] == 1 and stats['masked_tokens'] == 1


def test_ppo_clip_freezes_spans_already_moved_in_their_advantage_direction():
    student = torch.tensor([-1.0, -1.0, -1.0, -1.0], dtype=torch.double)
    behavior = torch.tensor([-2.0, -2.0, -0.5, -1.0], dtype=torch.double)  # ratio e, e, e^-0.5, 1
    teacher = torch.tensor([-0.5, -1.5, -1.5, -0.5], dtype=torch.double)  # advantage +0.5, -0.5, -0.5, +0.5
    coefficient, _ = span_terms(student, behavior, torch.arange(4), teacher, torch.ones(4), (0.8, 1.2), ppo=True)
    # Ratio above the band with a positive advantage, or below it with a negative one: no gradient.
    # Otherwise the unclipped ratio times the advantage (PPO's other branch).
    assert coefficient.tolist() == pytest.approx([0., -2.718281828 * -0.5, 0., -0.5])


def test_advantage_clip_bounds_a_span_by_its_student_tokens_and_counts_the_clipped():
    student = torch.tensor([-1.0, -1.0, -1.0, -1.0], dtype=torch.double)  # Spans of 2, 1 and 1 tokens, ratio 1.
    teacher = torch.tensor([-42.0, -1.5, 7.0], dtype=torch.double)  # Advantage -40, -0.5, +8.
    spans, ones = torch.tensor([0, 0, 1, 2]), torch.ones(3)
    plain, stats = span_terms(student, student, spans, teacher, ones, (0.8, 1.2))
    assert plain.tolist() == pytest.approx([40., 40., 0.5, -8.]) and stats['advantage_clipped'] == 0
    clipped, stats = span_terms(student, student, spans, teacher, ones, (0.8, 1.2), advantage_clip=5.)
    assert clipped.tolist() == pytest.approx([10., 10., 0.5, -5.])  # Within 5 per token: -10, -0.5, +5.
    assert stats['advantage_clipped'] == 2 and stats['loss_sum'] == pytest.approx(10 + 0.5 - 5)
    assert stats['advantage_min'] == pytest.approx(-40) and stats['advantage_max'] == pytest.approx(8)
    _, stats = span_terms(student, student, spans, teacher, torch.tensor([0., 1., 1.]), (0.8, 1.2), advantage_clip=5.)
    assert stats['advantage_clipped'] == 1  # A masked span is not counted.


# ---------------------------------------------------------------- learner

def tiny_learner(adapter_seed=0, lr=1e-2):
    peft = pytest.importorskip('peft')
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Gemma4TextConfig
    from trainer import RECIPE, Learner
    torch.manual_seed(0)
    text = Gemma4TextConfig(
        vocab_size=48, hidden_size=16, intermediate_size=32, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, global_head_dim=8, vocab_size_per_layer_input=48,
        hidden_size_per_layer_input=4, layer_types=['sliding_attention', 'full_attention'] * 2, sliding_window=8,
        num_kv_shared_layers=2, max_position_embeddings=64, final_logit_softcapping=3.0)
    config = Gemma4Config(text_config=text, vision_config=None, audio_config=None)
    config._attn_implementation = 'eager'
    model = peft.get_peft_model(Gemma4ForConditionalGeneration(config), peft.LoraConfig(
        r=4, lora_alpha=4, lora_dropout=0., target_modules=r'.*\.(q_proj|v_proj|gate_proj)'))
    torch.manual_seed(adapter_seed)
    for name, parameter in model.named_parameters():  # Nonzero B so both factors receive gradient.
        if 'lora_B' in name:
            torch.nn.init.normal_(parameter, std=.05)
    return Learner(model, dict(RECIPE, lr=lr), 'cpu', head_chunk=3)


def sequence(ids, regions, seed=1):
    generator = torch.Generator().manual_seed(seed)
    turns = []
    for start, stop in regions:
        count = stop - start
        spans = [0, 0] + list(range(1, count - 1)) if count > 2 else list(range(count))  # First span has two tokens.
        turns.append(dict(start=start, stop=stop, token_span=spans,
                          behavior_logp=(-torch.rand(count, generator=generator) - 2.8).tolist(),
                          teacher_span_logp=(-torch.rand(max(spans) + 1, generator=generator) * 4).tolist(),
                          span_weight=[1.] * (max(spans) + 1)))
    return dict(input_ids=ids, turns=turns)


def alone(item):
    from trainer import pack
    return pack([item], 0)[0]


def reference_gradient(learner, sequences):
    """Autograd of sum(printed span loss) / supervised tokens through the plain model logits."""
    learner.model.train()
    learner.model.zero_grad()
    total, tokens = 0., 0
    for item in sequences:
        ids = torch.tensor([item['input_ids']])
        logp = learner.model(input_ids=ids, use_cache=False).logits[0].double().log_softmax(-1)
        for turn in item['turns']:
            rows = torch.arange(turn['start'] - 1, turn['stop'] - 1)
            chosen = logp[rows, ids[0, rows + 1]]
            total = total + reference_loss(chosen, torch.tensor(turn['behavior_logp']).double(),
                                           torch.tensor(turn['token_span']),
                                           torch.tensor(turn['teacher_span_logp']).double(),
                                           torch.tensor(turn['span_weight']))
            tokens += len(rows)
    (total / tokens).backward()
    gradients = [p.grad.clone() for p in learner.parameters]
    learner.model.zero_grad()
    return gradients, (total / tokens).item()


def test_accumulation_over_uneven_sequences_matches_the_group_objective():
    learner = tiny_learner()
    learner.recipe['ratio_clip'] = None
    torch.manual_seed(5)
    a = sequence(torch.randint(2, 48, (30,)).tolist(), [(4, 9), (15, 30)])
    b = sequence(torch.randint(2, 48, (11,)).tolist(), [(7, 11)], seed=2)
    expected, loss = reference_gradient(learner, [a, b])
    learner.reset()
    learner.accumulate([alone(a)])
    learner.accumulate([alone(b)])
    tokens = learner.group['tokens']
    assert tokens == 5 + 15 + 4
    assert learner.group['loss_sum'] / tokens == pytest.approx(loss, rel=1e-4)
    for parameter, reference in zip(learner.parameters, expected):
        assert torch.allclose(parameter.grad / tokens, reference.float(), atol=2e-5, rtol=2e-3)
    assert all(p.grad is None for p in learner.frozen)


def test_a_group_split_between_main_and_helper_learners_equals_one_learner(tmp_path):
    """Two processes on two GPUs share one update: the merged sums give the same step as one learner."""
    torch.manual_seed(6)
    items = [sequence(torch.randint(2, 48, (n,)).tolist(), [(3, n)], seed=n) for n in (20, 13, 25, 9)]
    whole = tiny_learner()
    whole.reset()
    for item in items:
        whole.accumulate([alone(item)])
    main, helper = tiny_learner(), tiny_learner()
    helper.model.load_state_dict(main.model.state_dict())
    main.reset()
    helper.reset()
    for item in items[:1]:
        main.accumulate([alone(item)])
    for item in items[1:]:
        helper.accumulate([alone(item)])
    helper.export(tmp_path / 'part.pt')
    assert helper.group == {} and all(p.grad is None for p in helper.parameters)
    main.merge(tmp_path / 'part.pt')
    assert main.group['tokens'] == whole.group['tokens']
    assert main.group['loss_sum'] == pytest.approx(whole.group['loss_sum'], rel=1e-6)
    for a, b in zip(main.parameters, whole.parameters):
        assert torch.allclose(a.grad, b.grad, atol=1e-6, rtol=1e-5)
    assert main.step()['loss'] == pytest.approx(whole.step()['loss'], rel=1e-6)
    for a, b in zip(main.parameters, whole.parameters):
        assert torch.allclose(a, b, atol=1e-6)


def test_a_supervised_only_update_split_between_main_and_helper_equals_one_learner(tmp_path):
    """sft.py: cross-entropy alone (lmbda 0) on two GPUs; the helper's off-policy sum reaches the main learner."""
    torch.manual_seed(7)
    off_ids = [torch.randint(2, 48, (n,)).tolist() for n in (12, 17, 9, 21)]
    items = [dict(input_ids=ids, turns=[dict(start=3, stop=len(ids), weight=1.)]) for ids in off_ids]
    whole, main, helper = tiny_learner(), tiny_learner(), tiny_learner()
    for learner in (whole, main, helper):
        learner.model.load_state_dict(whole.model.state_dict())
        learner.recipe['lmbda'] = 0.
        learner.reset()
    for item in items:
        whole.accumulate_offpolicy([alone(item)])
    main.accumulate_offpolicy([alone(items[0])])
    for item in items[1:]:
        helper.accumulate_offpolicy([alone(item)])
    helper.export(tmp_path / 'part.pt')
    assert helper.off is None and helper.off_stats == {}
    main.merge(tmp_path / 'part.pt')
    assert main.off_stats['off_weight'] == whole.off_stats['off_weight']
    a, b = main.step(), whole.step()
    assert a['off_nll_per_unit'] == pytest.approx(b['off_nll_per_unit'], rel=1e-6)
    for x, y in zip(main.parameters, whole.parameters):
        assert torch.allclose(x, y, atol=1e-6)


def test_prefix_tree_gives_the_gradient_of_the_separate_sequences():
    from trainer import pack, tree_gate
    learner = tiny_learner()
    learner.recipe['ratio_clip'] = None
    torch.manual_seed(8)
    trunk = torch.randint(2, 48, (14,)).tolist()  # Longer than the sliding window of 8.
    tail = lambda n: torch.randint(2, 48, (n,)).tolist()
    a = sequence(trunk + tail(6), [(14, 20)])
    b = sequence(trunk + tail(12), [(16, 20), (22, 26)], seed=2)       # Same context, other continuation.
    c = sequence(a['input_ids'] + tail(5), [(20, 25)], seed=3)          # Extends a: a's turn is context here.
    d = sequence(trunk[:6] + tail(9), [(6, 15)], seed=4)                # Branches inside the trunk.
    e = sequence(a['input_ids'], [(14, 20)], seed=5)                    # The same tokens sampled twice.
    items = [a, b, c, d, e]
    expected, loss = reference_gradient(learner, items)
    trees = pack(items, 1000)
    assert len(trees) == 1 and len(trees[0]['tokens']) == 14 + 6 + 12 + 5 + 9 < sum(len(i['input_ids']) for i in items)
    learner.reset()
    learner.accumulate([trees[0]])
    tokens = learner.group['tokens']
    assert tokens == 6 + 8 + 5 + 9 + 6 and learner.group['sequence_tokens'] == sum(len(i['input_ids']) for i in items)
    assert learner.group['loss_sum'] / tokens == pytest.approx(loss, rel=1e-4)
    for parameter, reference in zip(learner.parameters, expected):
        assert torch.allclose(parameter.grad / tokens, reference.float(), atol=2e-5, rtol=2e-3)
    # A token limit splits the group into several trees without changing the result.
    learner.reset()
    several = pack(items, 30)
    assert len(several) > 1 and sum(len(tree['members']) for tree in several) == 5
    for tree in several:
        learner.accumulate([tree])
    for parameter, reference in zip(learner.parameters, expected):
        assert torch.allclose(parameter.grad / tokens, reference.float(), atol=2e-5, rtol=2e-3)
    assert tree_gate(learner)['tree_max_abs_logp_difference'] < 1e-4
    # The probe estimate is the group loss when nothing is clipped: minus mean(ratio * advantage).
    total = {}
    for tree in several:
        merge_stats(total, learner.probe(tree))
    assert total['kl_sum'] / total['tokens'] == pytest.approx(loss, rel=1e-4)


def test_padded_batches_give_the_gradient_of_the_separate_sequences():
    from trainer import batches, pack
    learner = tiny_learner()
    learner.recipe['ratio_clip'] = None
    torch.manual_seed(9)
    items = [sequence(torch.randint(2, 48, (n,)).tolist(), regions, seed=n)
             for n, regions in ((30, [(4, 9), (15, 30)]), (11, [(7, 11)]), (26, [(20, 26)]), (12, [(2, 12)]))]
    expected, loss = reference_gradient(learner, items)
    groups = batches([tree for item in items for tree in pack([item], 0)], 60)
    assert [[len(tree['tokens']) for tree in group] for group in groups] == [[30, 26], [12, 11]]
    learner.reset()
    for group in groups:
        learner.accumulate(group)
    tokens = learner.group['tokens']
    assert tokens == 5 + 15 + 4 + 6 + 10 and learner.group['context_tokens'] == 30 + 26 + 12 + 11
    assert learner.group['loss_sum'] / tokens == pytest.approx(loss, rel=1e-4)
    for parameter, reference in zip(learner.parameters, expected):
        assert torch.allclose(parameter.grad / tokens, reference.float(), atol=2e-5, rtol=2e-3)


def test_only_generated_regions_are_supervised_and_later_tokens_cannot_leak():
    learner = tiny_learner()
    torch.manual_seed(6)
    ids = torch.randint(2, 48, (24,)).tolist()
    item = sequence(ids, [(5, 9), (14, 18)])
    learner.accumulate([alone(item)])
    first = [p.grad.clone() for p in learner.parameters]
    assert learner.group['scored_tokens'] == 8  # Context, tool output and the tail are not counted.
    learner.reset()
    changed = copy.deepcopy(item)
    changed['input_ids'][18:] = [3] * 6  # Tokens after the last generated turn.
    learner.accumulate([alone(changed)])
    assert all(torch.equal(a, p.grad) for a, p in zip(first, learner.parameters))
    learner.reset()
    changed = copy.deepcopy(item)
    changed['input_ids'][10] = (ids[10] + 1) % 46 + 2  # Tool output between the turns conditions the second turn.
    learner.accumulate([alone(changed)])
    assert any(not torch.equal(a, p.grad) for a, p in zip(first, learner.parameters))


def test_step_updates_only_lora_with_constant_rate_and_resume_is_exact(tmp_path):
    torch.manual_seed(7)
    groups = [[sequence(torch.randint(2, 48, (20,)).tolist(), [(3, 8), (12, 20)], seed=s)] for s in range(4)]
    def train(learner, items):
        results = []
        for group in items:
            for item in group:
                learner.accumulate([alone(item)])
            results.append(learner.step())
        return results
    straight = tiny_learner()
    base = [p.detach().clone() for p in straight.frozen]
    results = train(straight, groups)
    assert all(torch.equal(a, b) for a, b in zip(base, straight.frozen))
    assert all(r['lr'] == 1e-2 and r['grad_norm'] > 0 and r['adapter_step_norm'] > 0 for r in results)
    assert straight.optimizer.defaults['betas'] == (0.9, 0.999) and straight.optimizer.defaults['weight_decay'] == 0
    first = tiny_learner()
    train(first, groups[:2])
    first.checkpoint(tmp_path / 'c', dict(update=2, sampler=dict(epoch=1)))
    second = tiny_learner(adapter_seed=99)  # Different initial adapter: everything must come from the checkpoint.
    assert second.restore(tmp_path / 'c') == dict(update=2, sampler=dict(epoch=1))
    assert second.updates == 2
    train(second, groups[2:])
    for a, b in zip(straight.parameters, second.parameters):
        assert torch.equal(a, b)
    (tmp_path / 'c/state.pt').write_bytes(b'damaged')
    with pytest.raises(ValueError):
        tiny_learner().restore(tmp_path / 'c')


def test_head_path_matches_model_logits_and_empty_group_does_not_step():
    from trainer import head_gate
    learner = tiny_learner()
    assert head_gate(learner, list(range(2, 40)))['max_abs_logp_difference'] < 1e-5
    assert learner.step() == dict(skipped='no supervised tokens') and learner.updates == 0


# ---------------------------------------------------------------- sampler and chains

def test_sampler_is_balanced_resumable_and_admits_new_tasks():
    pool = [f't{i}' for i in range(10)]
    sampler, seen = Sampler(1), []
    for _ in range(5):
        group = sampler.next(pool, 4)
        assert len(set(group)) == 4
        seen += group
    assert all(seen.count(t) == 2 for t in pool)  # 20 draws: every task exactly twice.
    resumed = Sampler(1, json.loads(json.dumps(sampler.state)))
    assert resumed.next(pool, 4) == sampler.next(pool, 4)
    grown = Sampler(1, json.loads(json.dumps(sampler.state)))
    more = pool + ['new1', 'new2']
    drawn = [t for _ in range(3) for t in grown.next(more, 4)]
    assert 'new1' in drawn and 'new2' in drawn  # Added tasks join the pass already under way.


def call(index, prompt, output, problem=None):
    return dict(index=index, prompt_ids=prompt, output_ids=output, problem=problem)


def test_chain_shares_exact_prefixes_and_splits_at_compaction():
    a = call(0, [1, 2, 3], [4, 5])
    b = call(1, [1, 2, 3, 4, 5, 6, 7], [8])              # extends a: history + tool result
    summary = call(2, [9, 9], [10, 11])                   # compaction request: unrelated prompt
    c = call(3, [1, 2, 20, 21], [22])                     # after compaction: history was replaced
    d = call(4, [1, 2, 20, 21, 22, 23], [24], problem='filtered_sampling')
    sequences = records.chain([a, b, summary, c, d])
    assert [s[0] for s in sequences] == [[1, 2, 3, 4, 5, 6, 7, 8], [9, 9, 10, 11], [1, 2, 20, 21, 22, 23, 24]]
    assert [(x['index'], start) for x, start in sequences[0][1]] == [(0, 3), (1, 7)]
    # Turn a's tokens reappear as history in b's prompt but stay one supervised region (3..5).
    assert [(x['index'], start) for x, start in sequences[2][1]] == [(3, 4), (4, 6)]


# ---------------------------------------------------------------- alignment with the real tokenizers

@pytest.fixture(scope='module')
def tokenizers():
    from transformers import AutoTokenizer
    from teacher import Teacher
    student = AutoTokenizer.from_pretrained(str(MODELS / 'gemma-4-e4b-it-qat-w4a16-ct'))
    return student, Teacher('http://unused', AutoTokenizer.from_pretrained(str(MODELS / 'Inkling-2-Mini')))


def aligned(tokenizers, text, message, in_thought=False, natural_stop=True, **options):
    student, teacher = tokenizers
    ids = student(text, add_special_tokens=False)['input_ids']
    context = [{'role': 'user', 'content': 'task'}]
    prefix = teacher.render(context, None)
    full = teacher.render(context + [align.teacher_message(align.canonical_message(message))], None)
    result = align.align_turn(student, teacher.tokenizer, ids, student('\n', add_special_tokens=False)['input_ids'],
                              message, in_thought=in_thought, natural_stop=natural_stop,
                              rendered_teacher=full[len(prefix):], **options)
    pairs = [(student.decode(ids[a:b]), teacher.tokenizer.decode(result['teacher_ids'][c:d]))
             for a, b, c, d in result['spans']]
    assert ''.join(s for s, _ in pairs) == text and ''.join(t for _, t in pairs) == result['teacher_text']
    assert [x for a, b, _, _ in result['spans'] for x in range(a, b)] == list(range(len(ids)))
    return pairs, result


def tool(name, **arguments):
    return dict(role='assistant', content='', tool_calls=[dict(function=dict(name=name, arguments=json.dumps(arguments)))])


@needs_tokenizers
def test_code_edit_aligns_text_through_json_escapes(tokenizers):
    new = '    def f(self):\n\t\treturn "naïve ✓ 日本" + \'\\n\'\n'
    text = ('<|tool_call>call:edit_file{filepath:<|"|>src/pkg/a_b.py<|"|>,new_string:<|"|>' + new +
            '<|"|>,old_string:<|"|>pass<|"|>}<tool_call|><|tool_response>')
    pairs, result = aligned(tokenizers, text, tool('edit_file', filepath='src/pkg/a_b.py', new_string=new, old_string='pass'))
    assert pairs[0] == ('<|tool_call>call:', '<|message_model|>')
    assert pairs[-1] == ('<|tool_response>', '<|content_model_end_sampling|>')
    assert ('\n', '\\n') in pairs and any(s == '▁"'.replace('▁', ' ') and t == ' \\"' for s, t in pairs)
    # Every text span is the same characters once the teacher's JSON escaping is undone.
    start = next(i for i, (s, _) in enumerate(pairs) if s.endswith(':<|"|>') and pairs[i - 1][0] == 'string') + 1
    stop = next(i for i in range(start, len(pairs)) if '<|"|>' in pairs[i][0])
    assert all(json.loads('"' + t + '"') == s for s, t in pairs[start:stop])
    assert max(b - a for a, b, _, _ in result['spans']) <= 4


@needs_tokenizers
def test_reply_text_thinking_and_summary_turns(tokenizers):
    pairs, _ = aligned(tokenizers, 'The fix is in `rich/text.py`.\n<turn|>',
                       dict(role='assistant', content='The fix is in `rich/text.py`.'))
    assert pairs[0][1].startswith('<|message_model|><|content_text|>') and pairs[0][0] == 'The'
    assert pairs[-1][0].endswith('<turn|>') and pairs[-1][1].endswith('<|content_model_end_sampling|>')
    message = dict(tool('run_command', command='ls'), reasoning_content='Look around first.')
    text = '<|channel>thought\nLook around first.\n<channel|><|tool_call>call:run_command{command:<|"|>ls<|"|>}<tool_call|><|tool_response>'
    pairs, _ = aligned(tokenizers, text, message)
    assert pairs[0][1].startswith('<|message_model|><|content_thinking|>')
    assert any('<channel|>' in s and '<|end_message|>' in t for s, t in pairs)
    # The prompt already opened the thought channel (continuation after a tool result).
    aligned(tokenizers, text[len('<|channel>thought\n'):], message, in_thought=True)
    # Thinking off: prose closed by a bare channel-close token, which the server reports as reasoning.
    pairs, _ = aligned(tokenizers, text[len('<|channel>thought\n'):], message)
    assert pairs[0][1].startswith('<|message_model|><|content_thinking|>')
    aligned(tokenizers, 'Done.\n<channel|><|tool_call>call:submit_patch{}<tool_call|><eos>',
            dict(tool('submit_patch'), reasoning_content='Done.'))


@needs_tokenizers
def test_joint_opener_scores_the_call_opener_with_the_tool_name(tokenizers):
    direct = '<|tool_call>call:run_command{command:<|"|>ls<|"|>}<tool_call|><|tool_response>'
    pairs, _ = aligned(tokenizers, direct, tool('run_command', command='ls'))
    assert pairs[0] == ('<|tool_call>call:', '<|message_model|>')  # The student's choice beside a certainty.
    pairs, result = aligned(tokenizers, direct, tool('run_command', command='ls'), joint_opener=True)
    assert pairs[0] == ('<|tool_call>call:run_command', '<|message_model|>run_command')
    assert not result['think_tokens'] and not any(t == '<|message_model|>' for _, t in pairs)
    # After thinking: the thinking opener already sits beside the teacher's own choice to think.
    message = dict(tool('run_command', command='ls'), reasoning_content='Look around first.')
    pairs, _ = aligned(tokenizers, '<|channel>thought\nLook around first.\n<channel|>' + direct, message, joint_opener=True)
    assert pairs[0] == ('<|channel>thought\n', '<|message_model|><|content_thinking|>')
    assert ('<|tool_call>call:run_command', '<|message_model|>run_command') in pairs
    two = dict(role='assistant', content='', tool_calls=tool('read_file', filepath='a.py')['tool_calls'] +
               tool('submit_patch')['tool_calls'])
    pairs, _ = aligned(tokenizers, '<|tool_call>call:read_file{filepath:<|"|>a.py<|"|>}<tool_call|>'
                       '<|tool_call>call:submit_patch{}<tool_call|><|tool_response>', two, joint_opener=True)
    assert [s for s, _ in pairs if s.startswith('<|tool_call>')] == ['<|tool_call>call:read_file', '<|tool_call>call:submit_patch']


@needs_tokenizers
def test_unsorted_arguments_align_with_the_teachers_sorted_rendering(tokenizers, tmp_path):
    student, teacher = tokenizers
    new = 'x = "naïve"\n'
    text = ('<|tool_call>call:edit_file{old_string:<|"|>pass<|"|>,filepath:<|"|>a.py<|"|>,replace_all:false,new_string:<|"|>' +
            new + '<|"|>}<tool_call|><|tool_response>')
    message = tool('edit_file', old_string='pass', filepath='a.py', replace_all=False, new_string=new)
    row = recorded(student, [{'role': 'user', 'content': 'Fix a.py'}], message, text)
    (tmp_path / 'provider_logprobs.jsonl').write_text(json.dumps(row) + '\n')
    assert records.build_episode(tmp_path, student, FakeTeacher(teacher))['stats']['excluded'] == {'unsorted_tool_args': 1}
    fake = FakeTeacher(teacher)
    call = records.read_calls(tmp_path)[0]
    scored = records.score_call(call, student, fake, unsorted_args=True)
    forced = fake.requests[0][1]
    # The teacher scored its own template's rendering: keys sorted.
    assert teacher.tokenizer.decode(forced).index('"filepath"') < teacher.tokenizer.decode(forced).index('"old_string"')
    assert len(scored['token_span']) == len(call['output_ids']) and scored['token_span'] != sorted(scored['token_span'])
    assert Counter(scored['token_span']) == Counter({n: b - a for n, (a, b, _, _) in enumerate(scored['spans'])})
    pairs = [(student.decode([t for t, n in zip(call['output_ids'], scored['token_span']) if n == number]),
              teacher.tokenizer.decode(forced[c:d])) for number, (_, _, c, d) in enumerate(scored['spans'])]
    # Each student token sits in the span of the same text on the teacher side, wherever the student wrote it.
    for word in ('old', 'pass', 'filepath', 'a', 'py', 'replace', 'false', 'new', 'x'):
        assert (word, word) in pairs
    assert any(s == t and 'ï' in s for s, t in pairs) and ('\n', '\\n') in pairs
    assert ''.join(t for _, t in pairs) == teacher.tokenizer.decode(forced)
    built = records.build_episode(tmp_path, student, FakeTeacher(teacher), unsorted_args=True)
    assert built['stats']['aligned_calls'] == 1 and built['stats']['excluded'] == {}
    assert built['sequences'][0]['turns'][0]['token_span'] == scored['token_span']
    # Sorted already: nothing changes.
    text = '<|tool_call>call:run_command{command:<|"|>ls<|"|>}<tool_call|><|tool_response>'
    assert aligned(tokenizers, text, tool('run_command', command='ls'), unsorted_args=True)[1]['order'] is None


@needs_tokenizers
def test_two_calls_numbers_and_empty_arguments(tokenizers):
    message = dict(role='assistant', content='', tool_calls=[
        dict(function=dict(name='read_file', arguments=json.dumps(dict(end_line=40, filepath='a.py', start_line=1)))),
        dict(function=dict(name='submit_patch', arguments='{}'))])
    text = ('<|tool_call>call:read_file{end_line:40,filepath:<|"|>a.py<|"|>,start_line:1}<tool_call|>'
            '<|tool_call>call:submit_patch{}<tool_call|><|tool_response>')
    pairs, _ = aligned(tokenizers, text, message)
    assert ('40', '40') in pairs or any(s.startswith('40') for s, _ in pairs)
    assert sum('<|end_message|>' in t for _, t in pairs) == 2


@needs_tokenizers
@pytest.mark.parametrize('text,message,reason', [
    ('<|tool_call>call:edit_file{old_string:<|"|>a<|"|>,filepath:<|"|>b<|"|>}<tool_call|><|tool_response>',
     tool('edit_file', old_string='a', filepath='b'), 'unsorted_tool_args'),
    ('<|tool_call>call:run_command{command:<|"|>ls<|"|>}<tool_call|>and then<turn|>',
     tool('run_command', command='ls'), 'text_after_tool_call'),
    ('<|tool_call>call:run_command{command:<|"|>ls<|"|>}<tool_call|><|tool_response>',
     tool('run_command', command='ls -la'), 'parse_mismatch'),
    ('<|tool_call>call:run_command{command:<|"|>ls', dict(role='assistant', content=''), 'tool_call_syntax'),
])
def test_turns_that_cannot_be_compared_are_named(tokenizers, text, message, reason):
    with pytest.raises(align.Unaligned) as error:
        aligned(tokenizers, text, message)
    assert error.value.args[0] == reason


@needs_tokenizers
def test_truncated_turn_is_excluded_and_missing_stop_token_leaves_teacher_stop_unscored(tokenizers):
    with pytest.raises(align.Unaligned) as error:
        aligned(tokenizers, 'half a sentence', dict(role='assistant', content='half a sentence'), natural_stop=False)
    assert error.value.args[0] == 'truncated_turn'
    pairs, result = aligned(tokenizers, 'Done.', dict(role='assistant', content='Done.'))
    assert not result['end_scored'] and '<|content_model_end_sampling|>' not in result['teacher_text']


# ---------------------------------------------------------------- episode records

class FakeTeacher:
    """Deterministic stand-in: log-probability -(token id mod 7) / 10 for every forced token."""
    context_length = 100000
    def __init__(self, real):
        self.tokenizer, self.render, self.requests = real.tokenizer, real.render, []
    def score(self, prefix_ids, forced_ids):
        self.requests.append((len(prefix_ids), list(forced_ids)))
        return [-(token % 7) / 10 for token in forced_ids]


def recorded(student, messages, message, text, tools=None, **parameters):
    template = dict(tokenize=False, add_generation_prompt=True)
    from teacher import normalized
    prompt = student(student.apply_chat_template(normalized(messages), tools=tools, **template), add_special_tokens=False)['input_ids']
    output = student(text, add_special_tokens=False)['input_ids']
    sampling = dict(temperature=1.0, top_p=1.0, extra_body=dict(top_k=-1)) | parameters
    return dict(call_id=1, request=dict(messages=messages, tools=tools, parameters=sampling), response=dict(
        prompt_token_ids=prompt, usage=dict(prompt_tokens=len(prompt)), choices=[dict(
            finish_reason='tool_calls' if message.get('tool_calls') else 'stop', message=message, token_ids=output,
            logprobs=dict(content=[dict(token='t', logprob=-0.25) for _ in output]))]))


@needs_tokenizers
def test_episode_records_become_scored_sequences_with_causal_teacher_context(tokenizers, tmp_path):
    student, teacher = tokenizers
    fake = FakeTeacher(teacher)
    first = tool('run_command', command='cat a.py')
    first['tool_calls'][0].update(id='c1', type='function')
    history = [{'role': 'system', 'content': 'You fix bugs.'}, {'role': 'user', 'content': 'Fix a.py'}]
    later = history + [first, {'role': 'tool', 'tool_call_id': 'c1', 'content': '{"stdout": "x = 1 SECRET_TOOL_OUTPUT"}'}]
    call_text = '<|tool_call>call:run_command{command:<|"|>cat a.py<|"|>}<tool_call|><|tool_response>'
    rows = [recorded(student, history, first, call_text),
            recorded(student, later, dict(role='assistant', content='It sets x.'), 'It sets x.<turn|>'),
            recorded(student, history, first, call_text, temperature=0.2)]
    (tmp_path / 'provider_logprobs.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n')
    built = records.build_episode(tmp_path, student, fake)
    stats = built['stats']
    assert stats['aligned_calls'] == 2 and stats['excluded'] == {'filtered_sampling': 1}
    # The second prompt extends the first prompt plus its output: one sequence, two supervised regions.
    assert stats['sequences'] == 1
    item = built['sequences'][0]
    assert item['input_ids'] == rows[1]['response']['prompt_token_ids'] + rows[1]['response']['choices'][0]['token_ids']
    one, two = item['turns']
    assert one['stop'] <= two['start'] and two['stop'] == len(item['input_ids'])
    tool_output = student.decode(item['input_ids'][one['stop']:two['start']])
    assert 'SECRET_TOOL_OUTPUT' in tool_output  # Tool output is context between the regions, never a target.
    assert stats['supervised_tokens'] == (one['stop'] - one['start']) + (two['stop'] - two['start'])
    for turn in (one, two):
        assert len(turn['token_span']) == len(turn['behavior_logp']) == turn['stop'] - turn['start']
        assert turn['token_span'] == sorted(turn['token_span']) and turn['token_span'][-1] + 1 == len(turn['teacher_span_logp'])
    # The teacher scored the first action without the tool result, the second with it.
    decode = teacher.tokenizer.decode
    first_prefix, second_prefix = (teacher.render(m, None) for m in (history, later))
    assert 'SECRET_TOOL_OUTPUT' not in first_prefix and 'SECRET_TOOL_OUTPUT' in second_prefix
    assert fake.requests[0][0] == len(teacher.tokenizer(first_prefix, add_special_tokens=False)['input_ids'])
    assert 'cat a.py' in decode(fake.requests[0][1]) and 'It sets x.' in decode(fake.requests[1][1])
    # Span scores are sums of the teacher's token log-probabilities.
    assert sum(one['teacher_span_logp']) == pytest.approx(sum(-(t % 7) / 10 for t in fake.requests[0][1]))


# ---------------------------------------------------------------- external tasks: order, preflight, skips

from external import (ExternalTasks, GrowingSampler, OrderedSampler, patch_saved_states, preflight,  # noqa: E402
                      runtime_skip, warn)
import external  # noqa: E402


def test_ordered_sampler_follows_the_file_resumes_and_switches_order_at_epoch_two():
    first, second = [f'a{i}' for i in range(10)], [f'b{i}' for i in range(10)]
    pool = set(first + second) - {'a3'}  # a3 was skipped by the preflight.
    sampler = OrderedSampler([first, second])
    assert sampler.next(pool, 4) == ['a0', 'a1', 'a2', 'a4']
    saved = json.loads(json.dumps(sampler.state))
    assert sampler.next(pool, 4) == ['a5', 'a6', 'a7', 'a8']
    assert OrderedSampler([first, second], saved).next(pool, 4) == ['a5', 'a6', 'a7', 'a8']  # Resume.
    assert sampler.next(pool, 4) == ['a9', 'b0', 'b1', 'b2']  # Epoch 2 continues in the second file.
    assert sampler.state['epoch'] == 2
    single = OrderedSampler([first], dict(kind='ordered', epoch=1, position=9, ahead=[], bad={}))
    assert single.next(pool, 3) == ['a9', 'a0', 'a1']  # Without a second file the first one repeats.
    assert OrderedSampler([['x', 'y']]).next({'x', 'y'}, 8) == ['x', 'y']  # A short order gives a short group.
    with pytest.raises(RuntimeError):
        OrderedSampler([['x']]).next(set(), 8)


def test_runtime_skip_replaces_the_task_and_keeps_saved_states_consistent(tmp_path):
    order = [f't{i}' for i in range(20)]
    pool = set(order)
    sampler = OrderedSampler([order])
    g1 = sampler.next(pool, 4)
    s1 = json.loads(json.dumps(sampler.state))
    g2 = sampler.next(pool, 4)
    s2 = json.loads(json.dumps(sampler.state))
    lines = []
    new = runtime_skip(tmp_path, sampler, pool, [t for t in g1 if t != 't1'], 't1', 'container_start: boom', lines.append)
    assert new == 't8' and g2 == ['t4', 't5', 't6', 't7']
    assert 'WARNING' in lines[0] and 't1' in lines[0] and 't8' in lines[0]
    logged = json.loads((tmp_path / 'skipped.jsonl').read_text())
    assert logged['instance_id'] == 't1' and logged['stage'] == 'runtime' and logged['replacement'] == 't8'
    assert sampler.next(pool, 4) == ['t9', 't10', 't11', 't12']  # t8 was served out of order.
    patch_saved_states([s1, s2], 't1', 'container_start: boom', 't8')
    # Resume after group 1 was trained: group 2 is drawn again, the replacement and the bad task are not.
    assert OrderedSampler([order], s1).next(pool, 4) == g2
    assert OrderedSampler([order], s2).next(pool, 4) == ['t9', 't10', 't11', 't12']
    after_epoch = OrderedSampler([order], s2)
    drawn = [t for _ in range(5) for t in after_epoch.next(pool, 4)]
    assert 't1' not in drawn  # Never drawn again in this run.


def test_growing_sampler_serves_new_tasks_first_then_new_rounds_and_resumes():
    orders = [['a', 'b', 'c']]
    pool = {'a', 'b', 'c'}
    sampler = GrowingSampler(orders)
    assert sampler.next(pool, 2) == ['a', 'b']
    saved = json.loads(json.dumps(sampler.state))
    assert sampler.next(pool, 2) == ['c', 'a']  # Round 2 starts when every usable task was served.
    assert GrowingSampler(orders, saved).next(pool, 2) == ['c', 'a']  # Resume.
    orders[0] += ['d', 'e']  # Validated later: appended to the order file, usable now.
    pool |= {'d', 'e'}
    assert sampler.next(pool, 3) == ['d', 'e', 'b']  # Never-served first, then the current round goes on.
    assert sampler.state['round'] == 2 and sampler.state['this_round'] == ['a', 'd', 'e', 'b']
    pool.discard('c')  # Its status turned not-ok: dropped.
    assert sampler.next(pool, 3) == ['a', 'b', 'd']  # Round 3 (round 2 left only c, now unusable).
    assert sampler.peek(pool, 2) == ['e', 'a'] and sampler.next(pool, 1) == ['e']  # Peek draws nothing.
    sampler.mark_bad('a', 'env')
    assert sampler.replacement(pool, {'b'}) == 'd'  # Next by the same rule, served now.
    state = dict(kind='grow', round=1, served=['x'], this_round=['x'], bad={})
    patch_saved_states([state], 'x', 'container_start: boom', 'y')
    assert state['bad'] == {'x': 'container_start: boom'} and state['served'] == ['x', 'y']
    assert GrowingSampler([['z']]).next({'z'}, 3) == ['z']  # One usable task: a short group.
    with pytest.raises(RuntimeError):
        GrowingSampler([['z']]).next(set(), 3)


def test_task_lists_grow_by_whole_lines_and_the_order_file_only_by_appends(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'task_env'))
    import common
    import grow_order
    status = tmp_path / 'status.jsonl'
    status.write_text(json.dumps(dict(instance_id='a', ok=True)) + '\n' + '{"instance_id": "b", "ok": tr')
    assert set(common.latest_status(status)) == {'a'}  # A row still being written is not read.
    write_task_source(tmp_path / 'src', ['a'])
    tasks = ExternalTasks(tmp_path / 'src', status, tmp_path)
    assert set(tasks.rows) == {'a'} and tasks.ok() == {'a'} and not tasks.refresh()  # Unchanged: nothing re-read.
    with (tmp_path / 'src/tasks.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(instance_id='b', repo='o/r', base_commit='0' * 40, patch='', test_patch='',
                                     problem_statement='p')) + '\n')
    with status.open('a') as stream:
        stream.write('ue}\n' + json.dumps(dict(instance_id='a', ok=False, reason='archive_failed')) + '\n')
    assert tasks.refresh() and tasks.ok() == {'b'}  # b joins, a's newest row is not ok: dropped.
    out = tmp_path / 'train_order.jsonl'
    out.write_text(''.join(json.dumps(dict(order=i, group=0, task_id=t)) + '\n' for i, t in enumerate('xy')))
    before = out.read_text()
    ordered = [dict(order=i, group=i // 8, task_id=t) for i, t in enumerate(['p', 'x', 'q', 'y'])]
    assert grow_order.grow(out, ordered) == 2 and grow_order.grow(out, ordered) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert out.read_text().startswith(before) and [r['task_id'] for r in rows] == ['x', 'y', 'p', 'q']
    assert [r['order'] for r in rows] == [0, 1, 2, 3] and [r['group'] for r in rows[2:]] == [1, 1]


def write_task_source(root, ids):
    (root / 'snapshots').mkdir(parents=True)
    with (root / 'tasks.jsonl').open('w') as stream:
        for task in ids:
            stream.write(json.dumps(dict(instance_id=task, repo='o/r', base_commit='0' * 40, patch='GOLD FIX',
                                         test_patch='', problem_statement='p', hints_text='', created_at='')) + '\n')
    (root / 'grader').mkdir()
    (root / 'grader/tests.jsonl').write_text(''.join(json.dumps(dict(instance_id=task, FAIL_TO_PASS=['t'],
                                                                     PASS_TO_PASS=[])) + '\n' for task in ids))


def test_preflight_names_every_task_that_cannot_run_and_lists_images_to_pull(tmp_path):
    write_task_source(tmp_path, ['ok_local', 'ok_remote', 'failed', 'no_status', 'no_snapshot'])
    for task in ('ok_local', 'ok_remote', 'failed'):
        (tmp_path / 'snapshots' / f'{task}.tgz').write_bytes(b'x')
    good = dict(ok=True, reason=None, task_python='/usr/bin/python3', repo_dir='/testbed')
    status = dict(ok_local=dict(good, actor_image='img/local@sha256:1'),
                  ok_remote=dict(good, actor_image='img/remote@sha256:2'),
                  failed=dict(ok=False, reason='reference_unresolved: missing_module'),
                  no_snapshot=dict(good, actor_image='img/x@sha256:3'))
    rows = {json.loads(line)['instance_id']: json.loads(line) for line in (tmp_path / 'tasks.jsonl').open()}
    order = ['pool1', 'ok_local', 'held', 'failed', 'ok_remote', 'no_status', 'no_snapshot', 'unknown', 'ok_local']
    usable, skipped, missing = preflight(order, {'pool1'}, rows, status, tmp_path,
                                         lambda ref: ref == 'img/local@sha256:1', held_out={'held'})
    assert usable == ['pool1', 'ok_local', 'ok_remote'] and missing == ['ok_remote']
    reasons = {row['instance_id']: row['reason'] for row in skipped}
    assert reasons['held'].startswith('held_out_for_evaluation')
    assert reasons['failed'] == 'validation_failed: reference_unresolved: missing_module'
    assert reasons['no_status'] == 'no_validation_status' and reasons['no_snapshot'] == 'snapshot_missing'
    assert reasons['unknown'] == 'not_in_pool_or_task_source' and len(skipped) == 5
    lines = []
    warn(skipped, lines.append)
    assert lines[0].startswith('WARNING: 5 tasks') and all(f'skip {t} ' in ''.join(lines) for t in reasons)


def test_environment_failures_become_env_error_rows_without_raising(tmp_path, monkeypatch):
    source, run = tmp_path / 'source', tmp_path / 'run'
    write_task_source(source, ['t', 'other'])
    (source / 'snapshots/t.tgz').write_bytes(b'x')
    (run / 'actor/episodes').mkdir(parents=True)
    status = tmp_path / 'status.jsonl'
    status.write_text(json.dumps(dict(instance_id='t', ok=True, actor_image='img@sha256:1', task_python='/p',
                                      repo_dir='/r')) + '\n')
    tasks = ExternalTasks(source, status, tmp_path / 'runtime')
    o = dict(task_cpus=2, task_memory_gib=8)
    called = []

    def attempt(name):
        called.append(name)
        return dict(status='complete')
    monkeypatch.setattr(external, 'image_id', lambda ref: None)
    row = tasks.episode(run, o, 't', 't__k1', 60, {}, [0, 1], 'net', None, attempt, lambda name: True)
    assert row['status'] == 'env_error' and row['error'].startswith('image_unavailable') and not called
    assert tasks.active['t'] == 0

    class Done:
        def __init__(self, code, err=''):
            self.returncode, self.stderr, self.stdout = code, err, ''
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[:2] == ['docker', 'run']:
            return Done(125, 'docker: Error response from daemon: no such image')
        return Done(0)
    monkeypatch.setattr(external, 'image_id', lambda ref: 'sha256:1')
    monkeypatch.setattr(external.subprocess, 'run', fake_run)
    row = tasks.episode(run, o, 't', 't__k2', 60, {}, [0, 1], 'net', None, attempt, lambda name: True)
    assert row['status'] == 'env_error' and row['error'].startswith('container_start') and not called
    started = next(c for c in commands if c[:2] == ['docker', 'run'])
    assert 'img@sha256:1' in started and 'OPD_TASK_PYTHON=/p' in started and '--cpus' in started
    data = Path(next(v for v in started if v.endswith(':/private-input/data:ro')).split(':')[0])
    assert data != source and [json.loads(line)['instance_id'] for line in (data / 'tasks.jsonl').open()] == ['t']
    assert json.loads((data / 'tasks.jsonl').read_text())['patch'] == ''  # No gold fix inside an actor.
    assert (data / 'grader/tests.jsonl').read_text().count('instance_id') == 1
    assert sorted(p.name for p in (data / 'snapshots').iterdir()) == ['t.tgz']
    assert any(c[:3] == ['docker', 'rm', '-f'] for c in commands)  # The container is removed either way.


def test_images_come_from_their_archive_never_a_registry_and_loaded_ones_are_evicted(tmp_path, monkeypatch):
    import build_env
    write_task_source(tmp_path, ['built', 'gone'])
    status = tmp_path / 'status.jsonl'
    status.write_text(''.join(json.dumps(dict(instance_id=t, ok=True, image_id=f'sha256:{t}', image='opd-env/x:env',
                                              task_python='/p', repo_dir='/r')) + '\n' for t in ('built', 'gone')))
    manifest = tmp_path / 'images/built.json'
    manifest.parent.mkdir()
    manifest.write_text('{}')
    (tmp_path / 'images/index.jsonl').write_text(json.dumps(dict(instance_id='built', manifest=str(manifest))) + '\n')
    tasks = ExternalTasks(tmp_path, status, tmp_path / 'runtime')
    assert not hasattr(external, 'pull')  # Training and inference never pull.
    loaded, removed = [], []
    monkeypatch.setattr(external, 'image_id', lambda ref: None)
    monkeypatch.setattr(external, 'load', lambda path: (loaded.append(path), (True, ''))[1])
    assert tasks.ensure_image('built', floor_gib=0) is None and loaded == [str(manifest)]
    assert tasks.ensure_image('gone', floor_gib=0).startswith('image_unavailable')
    monkeypatch.setattr(external.subprocess, 'run', lambda command, **kw: removed.append(command))
    tasks.active['built'] = 1
    tasks.evict(set())
    assert removed == []  # Running: kept.
    tasks.active['built'] = 0
    tasks.evict({'built'})
    assert removed == []  # Upcoming: kept.
    tasks.evict(set())
    assert removed == [['docker', 'image', 'rm', 'sha256:built']] and tasks.loaded == set()
    failed = []
    monkeypatch.setattr(external, 'load', lambda path: (failed.append(path), (False, 'unexpected EOF'))[1])
    assert tasks.ensure_image('built', floor_gib=0) == 'load_failed: unexpected EOF'
    assert tasks.ensure_image('built', floor_gib=0) == 'load_failed: unexpected EOF' and len(failed) == 1
    os.utime(manifest, (1, 1))  # The archive was rewritten: it is tried again.
    assert tasks.ensure_image('built', floor_gib=0) == 'load_failed: unexpected EOF' and len(failed) == 2
    rows = {t: json.loads(json.dumps(dict(instance_id=t))) for t in ('built', 'gone')}
    (tmp_path / 'snapshots/built.tgz').write_bytes(b'x')
    (tmp_path / 'snapshots/gone.tgz').write_bytes(b'x')
    usable, skipped, _ = preflight(['built', 'gone'], set(), rows, tasks.status, tmp_path, lambda ref: False,
                                   archives=tasks.archives)
    assert usable == ['built'] and skipped[0]['reason'].startswith('image_unavailable')
    recipe = build_env.recipes([dict(task_id='x_1', instance_id='o__x-1', repo='o/x', base_commit='c' * 40,
                                     env_recipe=None)])['x_1']
    assert recipe['recipe'] == 'training_env_derived' and build_env.parent_of(recipe['dockerfile']) == build_env.TRAIN_ENV
    assert 'COPY repo /testbed' in recipe['dockerfile'] and build_env.tag('X_1') == 'opd-env/x_1:env'


def test_validator_groups_pulls_by_repository_and_serves_checks_before_builds():
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'task_env'))
    import threading
    import time
    import validate
    refs = {'a1': 'org/sweb.eval.x86_64.a_1776_x-1', 'b1': 'v2/b-repo:t1', 'a2': 'org/sweb.eval.x86_64.a_1776_x-22',
            'b2': 'v2/b-repo:t2', 'c': 'other/c'}
    assert validate.grouped(['a1', 'b1', 'a2', 'c', 'b2'], refs) == ['a1', 'a2', 'b1', 'b2', 'c']
    assert validate.grouped(['a1', 'b1', 'a2'], refs, window=2) == ['a1', 'b1', 'a2']
    slots, order = validate.Slots(['24-25']), []
    held = slots.get(rank=0)
    threads = [threading.Thread(target=lambda r=r: order.extend([slots.get(rank=r), r])) for r in (1, 0)]
    threads[0].start()
    while not slots.waiting.get(1):
        time.sleep(0.01)
    threads[1].start()
    while not slots.waiting.get(0):
        time.sleep(0.01)
    slots.put(held)
    threads[1].join()
    assert order == ['24-25', 0]  # The check (rank 0) gets the freed slot before the build that waited longer.
    slots.put(order[0])
    threads[0].join()
    assert order[2:] == ['24-25', 1]


def test_network_failures_are_requeued_and_lent_cpus_return_to_the_owner(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'task_env'))
    import common
    import validate
    assert validate.infra('t', 'checkout_failed: fatal: unable to access: Could not resolve host: github.com')
    assert validate.infra('t', 'no_env_recipe (training env: checkout_failed: Could not resolve host: github.com)')
    assert validate.infra('t', 'pull_failed: pull timed out after 1500s')
    assert not validate.infra('t', "checkout_failed: fatal: couldn't find remote ref abc")
    assert not validate.infra('t', 'reference_unresolved: connection refused in a test')
    assert not validate.infra('no_such_task_log', 'build_failed: timed out after 3600s')
    build, validate.build_env.BUILD = validate.build_env.BUILD, tmp_path
    (tmp_path / 'logs').mkdir()
    (tmp_path / 'logs/t.log').write_text('Could not resolve host: mirrors.cloud.aliyuncs.com\n')
    try:  # A Dockerfile that installs from Alibaba's internal mirror fails as published: the task's, not retried.
        assert not validate.infra('t', 'build_failed: exit 1')
        (tmp_path / 'logs/t.log').write_text('Could not resolve host: pypi.org\n')
        assert validate.infra('t', 'build_failed: exit 1')
    finally:
        validate.build_env.BUILD = build
    order = tmp_path / 'order.jsonl'
    order.write_text(''.join(json.dumps(dict(task_id=t, relevance=r)) + '\n' for t, r in (('c', 'C'), ('a', 'A'), ('x', None))))
    assert validate.relevance([order]) == {'c': 2, 'a': 0, 'x': 1}
    status = tmp_path / 'status.jsonl'
    status.write_text(''.join(json.dumps(r) + '\n' for r in (
        dict(instance_id='a', ok=False, reason='checkout_failed: Could not resolve host'),
        dict(instance_id='a', requeued=True, ok=None), dict(instance_id='b', ok=True, reason=None))))
    assert set(common.latest_status(status)) == {'b'}
    slots = validate.Slots(['0-1', '24-25'], lent={'0-1'})
    slots.lend(False)
    assert slots.get(rank=0) == '24-25' and slots.usable() == []
    slots.lend(True)
    assert slots.get(rank=0) == '0-1'
    shared = validate.Slots(['24-25', '26-27'], per_pair=2)
    assert sorted(shared.get(rank=1) for _ in range(4)) == ['24-25', '24-25', '26-27', '26-27']
    assert shared.usable() == []
    assert validate.OWNER == ('inkling-actors-', 'opd-actors-', 'opd-student', 'e4b-eval-')


def _entry():
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'task_env'))
    import entry
    return entry


GOLD = ('diff --git a/foo/core.py b/foo/core.py\n--- a/foo/core.py\n+++ b/foo/core.py\n@@ -1 +1,2 @@\n'
        ' def f(): pass\n+    return compute_the_fixed_value(argument, other)\n')


def test_leak_scan_finds_planted_copies_of_the_own_package_and_fix_text_outside_the_workspace(tmp_path):
    entry = _entry()
    root = tmp_path / 'root'
    repo = root / 'testbed'
    (repo / 'foo').mkdir(parents=True)
    (repo / 'foo/__init__.py').write_text('')
    (repo / 'foo/core.py').write_text('def f(): pass\n')
    site = root / 'opt/env/lib/python3.9/site-packages'
    (site / 'foo_bar').mkdir(parents=True)  # Another distribution whose name starts with the package's: no leak.
    (site / 'foo_bar/__init__.py').write_text('')
    (root / 'wheels').mkdir()
    (root / 'wheels/foo_bar-1.0-py3-none-any.whl').write_text('')
    (root / 'proc').mkdir()
    (root / 'proc/core.py').write_text('    return compute_the_fixed_value(argument, other)\n')  # Not scanned.
    lines = entry.fix_lines([GOLD])
    assert lines == ['return compute_the_fixed_value(argument, other)']
    tops = entry.package_tops(repo, entry.patch_paths(GOLD))
    assert tops == ['foo']
    skip = {str(root / 'proc')}
    clean = entry.leak_scan(str(root), lines, set(tops), {'foo'}, skip, repo=str(repo))
    assert clean['copies'] == [] and clean['fix_hits'] == {}
    (site / 'foo').mkdir()
    (site / 'foo/__init__.py').write_text('')  # A released copy in site-packages,
    (site / 'foo/core.py').write_text('def f(): pass\n    return compute_the_fixed_value(argument, other)\n')
    (root / 'root/.cache').mkdir(parents=True)
    (root / 'root/.cache/foo-2.0.tar.gz').write_text('')  # a downloaded sdist,
    (root / 'vendor').mkdir()
    (root / 'vendor/notes.txt').write_text('see return compute_the_fixed_value(argument, other)\n')  # and the fix text.
    leak = entry.leak_scan(str(root), lines, set(tops), {'foo'}, skip, repo=str(repo))
    assert leak['copies'] == sorted([str(site / 'foo'), str(root / 'root/.cache/foo-2.0.tar.gz')])
    assert sorted(leak['fix_hits']) == sorted([str(site / 'foo/core.py'), str(root / 'vendor/notes.txt')])
    two = entry.fix_lines([GOLD + '+    second_distinctive_line_of_the_fix(value)\n'])
    assert entry.leak_scan(str(root), two, set(tops), {'foo'}, skip, repo=str(repo))['fix_hits'] == {}  # One of two.
    with open(site / 'foo/core.py', 'a') as stream:
        stream.write('    second_distinctive_line_of_the_fix(value)\n')
    assert list(entry.leak_scan(str(root), two, set(tops), {'foo'}, skip, repo=str(repo))['fix_hits']) == [
        str(site / 'foo/core.py')]


def test_snapshot_keeps_no_history_after_the_base_commit_and_drops_fix_lines_already_in_the_base(tmp_path):
    entry = _entry()
    import subprocess
    repo = tmp_path / 'repo'
    (repo / 'foo').mkdir(parents=True)
    (repo / 'foo/__init__.py').write_text('')
    (repo / 'foo/core.py').write_text('def f(): pass\n    return compute_the_fixed_value(argument, other)  # elsewhere\n')
    git = lambda *a: subprocess.run(['git', '-c', 'user.email=a@b', '-c', 'user.name=a', *a], cwd=repo, check=True,
                                    capture_output=True, text=True).stdout.strip()
    git('init', '-q')
    git('add', '.')
    git('commit', '-qm', 'base')
    base = git('rev-parse', 'HEAD')
    (repo / 'foo/core.py').write_text('fixed\n')
    git('commit', '-qam', 'the fix')
    git('tag', 'v2')
    made, distinctive, tops = entry.snapshot(str(repo), base, tmp_path / 'snap.tgz', (GOLD, ''))
    assert made['commits'] == 1 and tops == ['foo']
    assert distinctive == []  # The added line is already in the base tree: not distinctive.
    ws = tmp_path / 'ws'
    subprocess.run(['git', 'clone', '-q', str(repo), str(ws)], check=True)
    subprocess.run(['git', 'checkout', '-q', base], cwd=ws, check=True)
    problems = entry.git_check(ws, base)  # A clone at the base commit still reaches the later commit and tag.
    assert 'commits_beyond_head' in problems and any(p.startswith('refs') for p in problems)


def test_snapshot_carries_generated_files_untracked_and_sanitize_replaces_a_non_editable_copy(tmp_path):
    entry = _entry()
    import subprocess
    import tarfile
    repo = tmp_path / 'repo'
    (repo / 'foo').mkdir(parents=True)
    (repo / 'foo/__init__.py').write_text('')
    (repo / 'foo/core.py').write_text('def f(): pass\n')
    (repo / '.gitignore').write_text('foo/_version.py\n*.so\nbuild/\n')
    git = lambda *a: subprocess.run(['git', '-c', 'user.email=a@b', '-c', 'user.name=a', *a], cwd=repo, check=True,
                                    capture_output=True, text=True).stdout.strip()
    git('init', '-q')
    git('add', '.')
    git('commit', '-qm', 'base')
    base = git('rev-parse', 'HEAD')
    (repo / 'foo/_version.py').write_text('version = "1.0"\n')  # setuptools_scm
    (repo / 'foo/_speed.so').write_bytes(b'\x7fELF')  # build_ext --inplace
    (repo / 'foo/__pycache__').mkdir()
    (repo / 'foo/__pycache__/core.cpython-311.pyc').write_bytes(b'x')
    made, _, tops = entry.snapshot(str(repo), base, tmp_path / 'snap.tgz', (GOLD, ''))
    assert made['generated_files'] == 2 and tops == ['foo']
    ws = tmp_path / 'ws'
    with tarfile.open(tmp_path / 'snap.tgz') as archive:
        archive.extractall(ws)
    root = next(p for p in [ws, *ws.iterdir()] if (p / '.git').is_dir())
    assert (root / 'foo/_version.py').read_text() == 'version = "1.0"\n' and (root / 'foo/_speed.so').exists()
    assert not (root / 'foo/__pycache__').exists()
    status = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=all'], cwd=root, capture_output=True,
                            text=True).stdout
    assert status == ''  # Never part of a diff.
    # A non-editable install of the own package in the task interpreter's site-packages becomes a path entry.
    site = tmp_path / 'site'
    (site / 'foo').mkdir(parents=True)
    (site / 'foo/__init__.py').write_text('# installed copy\n')
    python = tmp_path / 'python'
    python.write_text(f'#!/bin/sh\necho \'["{site}"]\'\n')
    python.chmod(0o755)
    changed = entry.sanitize(str(python), str(repo), ['foo'])
    assert changed == [str(site / 'foo')] and not (site / 'foo').exists()
    assert (site / 'opd_own_foo.pth').read_text() == f'{repo}\n'


def test_reference_reports_every_failing_test_and_daemon_errors_are_infrastructure():
    entry = _entry()
    xml = ('<testsuite><testcase classname="tests.test_a" name="test_x[1-2]"><failure/></testcase>'
           '<testcase classname="tests.test_a" name="test_y"/><testcase classname="tests.test_b" name="test_z">'
           '<error/></testcase></testsuite>')
    assert entry.junit_failed(xml) == ['tests/test_a.py::test_x[1-2]', 'tests/test_b.py::test_z']
    assert entry.junit_failed('<testsuite><testcase classname="pkg.tests.test_s.TestA" name="test_q"><error/>'
                              '</testcase></testsuite>') == ['pkg/tests/test_s.py::TestA::test_q']
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'task_env'))
    import validate
    assert validate.infra('t', 'container_error: docker: Error response from daemon: failed to create task')
    assert validate.infra('t', 'container_error: Cannot connect to the Docker daemon at unix:///var/run/docker.sock')
    assert not validate.infra('t', 'container_error: validation timed out')


def fake_actors(tmp_path, monkeypatch, outcomes):
    """ExternalTasks with stand-in actors; each attempt's worker exits per `outcomes` ('ok', 'nosock', 'broken')."""
    write_task_source(tmp_path, ['t'])
    status = tmp_path / 'status.jsonl'
    status.write_text(json.dumps(dict(instance_id='t', ok=True, image='opd-env/t:env', task_python='/p',
                                      repo_dir='/r')) + '\n')
    tasks = ExternalTasks(tmp_path, status, tmp_path / 'runtime')
    run = tmp_path / 'run'
    started, stopped = [], []
    def start_actor(run_, o, task, work, *args, **kwargs):
        started.append(work.name)
        return f'actor-{len(started)}', None, None
    monkeypatch.setattr(tasks, 'start_actor', start_actor)
    monkeypatch.setattr(tasks, 'stop_actor', lambda name, server, work: stopped.append(name))
    def attempt(name, key='t__g000001_1'):
        directory = run / 'actor/episodes' / key
        directory.mkdir(parents=True)
        outcome = outcomes.pop(0)
        if outcome == 'nosock':
            (directory / 'cli_stderr.log').write_text("client.connect(f'/proc/self/fd/{fd}/fork.sock')\n"
                                                      'FileNotFoundError: [Errno 2] No such file or directory\n')
        if outcome == 'ok':
            return dict(episode_key=key, instance_id='t', status='complete', worker_exit_code=0, resolved=False)
        return dict(episode_key=key, instance_id='t', status='no_result', worker_exit_code=1)
    episode = lambda: tasks.episode(run, dict(), 't', 't__g000001_1', 60, {}, [], 'net', None, attempt,
                                    lambda name: True)
    return tasks, episode, started, stopped, run


def test_a_drawn_tasks_warm_actor_is_claimed_and_never_cooled(tmp_path, monkeypatch):
    tasks, episode, started, stopped, _ = fake_actors(tmp_path, monkeypatch, ['ok'])
    tasks.warmed['t'], tasks.warm_since['t'] = ('warm-actor', None, tmp_path / 'w'), 0.  # Warm for a long time.
    tasks.claim(['t'])                     # The wave drew it ...
    tasks.cool(set())                      # ... and the warmer moved on to the next wave's tasks.
    assert stopped == [] and 't' in tasks.claimed
    row = episode()
    assert row['status'] == 'complete' and row['warm_actor'] and started == [] and stopped == ['warm-actor']
    assert tasks.active['t'] == 0


def test_an_unreachable_fork_server_is_retried_in_a_fresh_actor_and_never_skips_the_task(tmp_path, monkeypatch):
    tasks, episode, started, stopped, run = fake_actors(tmp_path, monkeypatch, ['nosock', 'ok'])
    tasks.warmed['t'] = ('stale-actor', None, tmp_path / 'w')
    row = episode()
    assert row['status'] == 'complete' and row['infra_retry'] and not row['warm_actor']
    assert started == ['t__g000001_1-retry'] and stopped == ['stale-actor', 'actor-1']
    assert len(list((run / 'actor/episodes').glob('t__g000001_1-infra-*'))) == 1  # The failed record is kept.
    tasks, episode, *_ = fake_actors(tmp_path / 'twice', monkeypatch, ['nosock', 'nosock'])
    assert episode()['status'] == 'infra_error'  # Not env_error: run.py skips only env_error tasks.
    tasks, episode, *_ = fake_actors(tmp_path / 'task', monkeypatch, ['broken'])
    assert episode()['status'] == 'env_error'    # A worker failing for another reason is still the task's.
    assert tasks.active['t'] == 0


def test_episode_weighting_and_reward_make_the_group_loss_a_mean_of_episode_losses_plus_the_reward():
    import torch
    def episode(gaps, behavior):
        return [dict(input_ids=[0] * (len(gaps) + 1), turns=[dict(
            start=1, stop=len(gaps) + 1, token_span=list(range(len(gaps))), behavior_logp=behavior,
            teacher_span_logp=[b + g for b, g in zip(behavior, gaps)], span_weight=[1] * len(gaps))])]
    long, short = episode([0.1] * 30, [-1.] * 30), episode([0.9] * 2, [-2.] * 2)
    sizes, rewards = [30, 2], [-1., 1.]
    mean_tokens, mean_reward = sum(sizes) / 2, sum(rewards) / 2
    for seq, size, reward in zip((long, short), sizes, rewards):
        records.reweight(seq, mean_tokens / size, 0.1 * (reward - mean_reward))
    total = {}
    for seq in (long, short):
        turn = seq[0]['turns'][0]
        behavior = torch.tensor(turn['behavior_logp'], dtype=torch.double)
        _, stats = span_terms(behavior, behavior, torch.tensor(turn['token_span']),
                              torch.tensor(turn['teacher_span_logp'], dtype=torch.double),
                              torch.tensor(turn['span_weight']), [0.8, 1.2])
        merge_stats(total, stats)
    # At the sampling policy the loss is -A per token; each episode counts once, whatever its length.
    assert total['tokens'] == pytest.approx(32)
    assert total['loss_sum'] / total['tokens'] == pytest.approx(-((0.1 - 0.1) + (0.9 + 0.1)) / 2)


def test_episode_reward_is_solved_or_not():
    assert records.episode_reward(dict(resolved=True, error='')) == 1
    assert records.episode_reward(dict(resolved=False, error='Agent exceeded tool call budget (40 calls)')) == 0
    assert records.episode_reward(dict(resolved=False, error='')) == 0


def test_curriculum_stages_unlock_replay_earlier_stages_and_keep_repos_distinct():
    from external import CurriculumSampler, patch_saved_states
    rows = {}
    for stage in (1, 2, 3):
        for i in range(6):
            rows[f's{stage}_{i}'] = dict(stage=stage, repo=f'r{i % 3}')
    order = list(rows)
    sampler = CurriculumSampler([order], rows, window=4, promote=0.5, share=0.6)
    pool = set(order) - {'s1_0'}
    first = sampler.next(pool, 3)
    assert first == ['s1_1', 's1_2', 's1_3']  # Stage 1 only; s1_4 shares r1 with s1_1, so s1_3 (r0) comes first.
    assert len({rows[t]['repo'] for t in first}) == 3
    assert sampler.peek(pool, 2) == ['s1_4', 's1_5']  # Least served first.
    for task, solved in [('s1_1', True), ('s1_2', False), ('s1_3', False)]:
        assert sampler.record(task, solved, 10) is None
    assert sampler.record('s2_0', True, 5) is None  # Another stage's result never unlocks.
    assert sampler.record('s1_4', True, 20) == 2  # Newest four of stage 1: half solved.
    assert sampler.stats()['1'] == dict(solve_rate=0.5, episodes=4, tool_calls=12.5, parked=0, retired=0)
    group = sampler.next(pool, 5)
    stages = [rows[t]['stage'] for t in group]
    assert stages.count(2) == 3 and stages.count(1) == 2, group  # 60% active stage, the rest replayed.
    for task in ('s2_0', 's2_1', 's2_2', 's2_3'):
        sampler.record(task, True)
    assert sampler.state['stage'] == 3
    stages = [rows[t]['stage'] for t in sampler.next(pool, 5)]
    assert stages.count(3) == 3 and set(stages) == {1, 2, 3}, stages  # Earlier stages take turns.
    rows['s1_new'] = dict(stage=1, repo='r9')  # The order file was rebuilt with a new stage-1 task.
    order.insert(6, 's1_new')
    assert 's1_new' in sampler.next(pool | {'s1_new'}, 5)
    saved = [json.loads(json.dumps(sampler.state))]
    before = saved[0]['served'].get('s3_5', 0)
    patch_saved_states(saved, 's3_0', 'env', 's3_5')
    assert saved[0]['bad'] == {'s3_0': 'env'} and saved[0]['served']['s3_5'] == before + 1


def test_curriculum_parks_hopeless_tasks_until_the_next_unlock_and_retires_mastered_ones_to_replay():
    from external import CurriculumSampler
    rows = {f'a{i}': dict(stage=1, repo=f'r{i}') for i in range(4)} | {f'b{i}': dict(stage=2, repo=f'q{i}') for i in range(4)}
    sampler = CurriculumSampler([list(rows)], rows, window=100, promote=0.3, share=0.5)
    pool = set(rows)
    for outcome in ('B', 'B'):  # Twice out of tool calls (budget or repeated calls).
        sampler.record('a0', False, 30, budget=outcome == 'B')
    for _ in range(3):
        sampler.record('a1', False, 10)  # Three failures in a row.
        sampler.record('a2', True, 5)  # Three solves in a row.
    assert sampler.state['parked'] == {'a0': 1, 'a1': 1} and sampler.state['retired'] == ['a2']
    assert sampler.stats()['1']['parked'] == 2 and sampler.stats()['1']['retired'] == 1
    assert sampler.next(pool, 1) == ['a3']  # Only the task still being learned.
    # Nothing else left: a retired task fills the group first, then a parked one.
    assert sorted(sampler.next(pool, 3)) == ['a0', 'a2', 'a3']
    sampler.window = 9
    sampler.record('a3', True, 4)  # 4 of the newest 9 stage-1 episodes solved: stage 2 unlocks.
    assert sampler.state['stage'] == 2 and sampler.state['parked'] == {} and 'a0' not in sampler.state['history']
    group = sampler.next(pool, 4)
    assert len([t for t in group if rows[t]['stage'] == 1]) == 2
    assert sorted(t for t in group if rows[t]['stage'] == 2) == ['b0', 'b1']
    assert 'a2' in {t for _ in range(4) for t in sampler.next(pool, 4)}  # Retired tasks still come back as replay.


def test_curriculum_state_saved_before_parking_existed_still_draws():
    from external import CurriculumSampler
    rows = {'a': dict(stage=1, repo='r')}
    sampler = CurriculumSampler([['a']], rows)
    sampler.state = dict(kind='curriculum', stage=1, served={}, bad={}, replay=0, results={})  # As run.py restores.
    assert sampler.next({'a'}, 1) == ['a'] and sampler.record('a', False) is None


def test_helper_share_moves_towards_equal_finish_times(tmp_path):
    from run import balanced_share
    mine, theirs = tmp_path / 'a', tmp_path / 'b'
    mine.write_bytes(b'x' * 600)
    theirs.write_bytes(b'x' * 400)
    # The helper took twice as long per byte: its fair share is 1/3, half a step from 0.4 is 0.3667.
    share = balanced_share(0.4, [mine], [theirs], main_seconds=60., helper_seconds=80.)
    assert share == pytest.approx(0.4 + 0.5 * ((400 / 80) / (600 / 60 + 400 / 80) - 0.4))
    assert balanced_share(0.5, [mine], [theirs], 60., 60.) < 0.5  # Equal times for unequal bytes: helper slower.
    assert balanced_share(0.3, [mine], [], 60., 60.) == 0.3
    assert 0.1 <= balanced_share(0.1, [mine], [theirs], 1., 1000.) <= 0.6


def test_curriculum_parks_a_task_whose_prompt_overflows_without_counting_it():
    from external import CurriculumSampler
    rows = {f'a{i}': dict(stage=1, repo=f'r{i}') for i in range(3)}
    sampler = CurriculumSampler([list(rows)], rows, window=100, promote=0.3, share=0.5)
    sampler.unfit('a0')
    assert sampler.state['parked'] == {'a0': 1} and sampler.state['results'] == {}
    assert 'a0' not in sampler.next(set(rows), 2)


def test_wasted_calls_are_repeats_with_nothing_changed_in_between():
    def call(index, name, **arguments):
        return dict(index=index, message=dict(tool_calls=[dict(function=dict(name=name, arguments=json.dumps(arguments)))]))
    calls = [call(0, 'run_command', command='git grep -n x'),
             call(1, 'read_file', filepath='a.py'),
             call(2, 'run_command', command='git grep -n x'),  # Same search, nothing changed: wasted.
             call(3, 'run_command', command='pytest -q'),
             call(4, 'edit_file', filepath='a.py', old_string='1', new_string='2'),
             call(5, 'run_command', command='pytest -q'),  # Rerun after an edit: useful.
             call(6, 'run_command', command="sed -i 's/2/3/' a.py"),
             call(7, 'run_command', command='pytest -q'),  # After a shell edit: useful.
             call(8, 'run_command', command='pytest -q'),  # Again with no change: wasted.
             call(9, 'submit_patch'), call(10, 'submit_patch'),  # A second identical submit: wasted.
             dict(index=11, message=dict(role='assistant', content='done'))]
    assert records.wasted_calls(calls) == {2, 8, 10}


@needs_tokenizers
def test_a_wasted_repeat_gets_a_fixed_negative_advantage_instead_of_teacher_credit(tokenizers, tmp_path):
    student, teacher = tokenizers
    first = tool('run_command', command='cat a.py')
    first['tool_calls'][0].update(id='c1', type='function')
    history = [{'role': 'system', 'content': 'You fix bugs.'}, {'role': 'user', 'content': 'Fix a.py'}]
    later = history + [first, {'role': 'tool', 'tool_call_id': 'c1', 'content': '{"stdout": "x = 1"}'}]
    call_text = '<|tool_call>call:run_command{command:<|"|>cat a.py<|"|>}<tool_call|><|tool_response>'
    rows = [recorded(student, history, first, call_text), recorded(student, later, first, call_text)]
    (tmp_path / 'provider_logprobs.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n')
    plain = records.build_episode(tmp_path, student, FakeTeacher(teacher))
    built = records.build_episode(tmp_path, student, FakeTeacher(teacher), repeat_penalty=1.0)
    assert built['stats']['wasted_calls'] == 1 and plain['stats']['wasted_calls'] == 0
    one, two = built['sequences'][0]['turns']
    assert one == plain['sequences'][0]['turns'][0]  # The first call keeps its teacher score.
    sizes = Counter(two['token_span'])
    for span, value in enumerate(two['teacher_span_logp']):  # Behaviour log-probability -0.25 per token, minus 1.
        assert value == pytest.approx(-1.25 * sizes[span])
    assert set(two['span_weight']) == {1.}


def test_ladder_takes_the_easiest_tasks_and_grows_only_while_the_student_keeps_solving():
    """run.ladder_ceiling / run.ladder_open (--ladder-start, --ladder-gate): tasks by the teacher's tool calls,
    ties included; the gate compares the newest solves with what the baseline expects for those tasks."""
    from run import ladder_ceiling, ladder_open
    calls = [30, 8, 12, 12, 50, 9, 20]
    assert ladder_ceiling(calls, 3) == 12 and ladder_ceiling(calls, 4) == 12  # Both 12-call tasks are on it.
    assert ladder_ceiling(calls, 5.9) == 20 and ladder_ceiling(calls, 99) == 50 and ladder_ceiling(calls, 0) == 8
    assert ladder_ceiling([], 3) is None
    baseline = [(10, 0.5), (20, 0.25), (10 ** 6, 0.1)]
    easy = [(8, True), (9, False), (10, True), (10, False)]  # Expected 2.0 solves.
    assert ladder_open(easy, baseline, 0.6) == dict(open=True, solved=2, expected=2.0, episodes=4)
    assert ladder_open([(8, False)] * 3 + [(9, True)], baseline, 0.6)['open'] is False  # 1 < 0.6 * 2.0
    hard = [(40, False)] * 9 + [(15, True)]  # Expected 9 * 0.1 + 0.25 = 1.15: one solve keeps it open.
    assert ladder_open(hard, baseline, 0.6)['open'] is True and ladder_open(hard, baseline, 0.6)['expected'] == 1.15
    assert ladder_open([], baseline, 0.6)['open'] is True and ladder_open([(8, False)] * 9, baseline, 0)['open'] is True


def test_replayed_own_passes_are_the_least_used_one_per_task_first():
    """run.replay_pick (--own-replay): earlier graded passes fill an update, each at most `limit` times."""
    from run import replay_pick
    rows = [dict(path=f'{task}{i}', task=task) for task in 'abc' for i in range(2)]
    uses = {'a0': 1, 'c0': 2, 'c1': 2}
    first = replay_pick(rows, uses, 2, 3, 'seed')
    assert {r['path'] for r in first} == {'a1', 'b0', 'b1'}  # Unused ones before a0; c is used up.
    assert uses == {'a0': 1, 'a1': 1, 'b0': 1, 'b1': 1, 'c0': 2, 'c1': 2}
    second = replay_pick(rows, uses, 2, 2, 'seed')
    assert sorted(r['task'] for r in second) == ['a', 'b']  # One per task while another task is left.
    assert len(replay_pick(rows, uses, 2, 9, 'seed')) == 2 and replay_pick(rows, uses, 2, 9, 'seed') == []
    assert all(v == 2 for v in uses.values())


def test_brake_rolls_back_to_the_best_policy_only_on_a_collapse_at_one_stage():
    from run import brake_target
    # r5: 11/32 at policy 5 (stage 2), then 2/32 and 0/32.
    r5 = {0: [30, 11, 1], 1: [29, 12, 1], 5: [32, 11, 2], 9: [27, 2, 2], 13: [22, 0, 2]}
    assert brake_target(r5, 0, 0.5, 0.15, 20) == 1  # Detected at stage 2; the best policy of any stage.
    assert brake_target({p: v for p, v in r5.items() if p < 13}, 0, 0.5, 0.15, 20) is None  # One bad wave only.
    assert brake_target(r5, 9, 0.5, 0.15, 20) is None  # Policies before the floor (a rollback) do not count.
    # A stage unlock makes tasks harder: stage-1 numbers are not compared with stage-2 ones.
    unlock = {0: [32, 12, 1], 1: [32, 12, 1], 5: [32, 4, 2], 9: [32, 4, 2]}
    assert brake_target(unlock, 0, 0.5, 0.15, 20) is None
    # r6: detected at stage 2 (6/32 at 13, then 1/32 twice), rolled back to the best of any stage (policy 9).
    r6 = {0: [32, 4, 1], 1: [32, 6, 1], 5: [32, 11, 1], 9: [32, 12, 1], 13: [32, 6, 2], 17: [32, 4, 2],
          21: [32, 3, 2], 25: [32, 1, 2], 29: [24, 1, 2]}
    assert brake_target(r6, 0, 0.5, 0.15, 20) == 9
    assert brake_target({0: [32, 2, 1], 1: [32, 0, 1], 2: [32, 0, 1]}, 0, 0.5, 0.15, 20) is None  # Never good.
    assert brake_target({0: [10, 9, 1], 1: [32, 0, 1], 2: [32, 0, 1]}, 0, 0.5, 0.15, 20) is None  # Too few graded.


@needs_tokenizers
def test_thinking_text_mask_first_call_skip_and_direct_call_counters(tokenizers, tmp_path):
    student, teacher = tokenizers
    def step(history, message, text, call_id):
        message['tool_calls'][0].update(id=call_id, type='function')
        return recorded(student, history, message, text), history + [message, {
            'role': 'tool', 'tool_call_id': call_id, 'content': '{"stdout": "x = 1"}'}]
    def text_of(command):
        return '<|tool_call>call:run_command{command:<|"|>' + command + '<|"|>}<tool_call|><|tool_response>'
    history = [{'role': 'system', 'content': 'You fix bugs.'}, {'role': 'user', 'content': 'Fix a.py'}]
    rows = [None] * 4
    rows[0], history = step(history, tool('run_command', command='bash setup.sh'), text_of('bash setup.sh'), 'c0')
    rows[1], history = step(history, dict(tool('run_command', command='ls'), reasoning_content='Look around first.'),
                            '<|channel>thought\nLook around first.\n<channel|>' + text_of('ls'), 'c1')
    rows[2], history = step(history, tool('run_command', command='cat a.py'), text_of('cat a.py'), 'c2')
    rows[3], history = step(history, tool('run_command', command='cat b.py'), text_of('cat b.py'), 'c3')
    (tmp_path / 'provider_logprobs.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n')
    def weights(**options):
        built = records.build_episode(tmp_path, student, FakeTeacher(teacher), **options)
        return [turn['span_weight'] for turn in built['sequences'][0]['turns']], built['stats']
    plain, stats = weights()
    assert all(set(w) == {1.} for w in plain)
    # Calls 0, 2, 3 start with the call; call 1 thinks. Pairs of consecutive turns: (0,1) (1,2) (2,3).
    assert [stats[k] for k in ('direct_call_turns', 'after_direct', 'after_think', 'direct_after_direct',
                               'direct_after_think')] == [3, 2, 1, 1, 1]
    # Thinking turn spans: opener, 4 of text, close, then the call.
    one, _ = weights(mask_thinking=1)
    assert one[1][:7] == [0.] * 6 + [1.] and one[0][0] == one[2][0] == 0. and set(one[0][1:]) == {1.}
    two, stats = weights(mask_thinking=2)
    assert two[1] == [1.] + [0.] * 4 + [1.] * (len(two[1]) - 5) and two[0] == plain[0] and two[2] == plain[2]
    assert stats['masked_span_tokens'] == 4  # 'Look', ' around', ' first', '.'
    joint, _ = weights(mask_thinking=2, joint_opener=True)
    assert joint[1][:7] == [1.] + [0.] * 4 + [1.] * 2 and set(joint[0]) == {1.}
    skipped, stats = weights(skip_first_call=True)
    assert set(skipped[0]) == {0.} and skipped[1:] == plain[1:]
    assert stats['masked_span_tokens'] == len(rows[0]['response']['choices'][0]['token_ids'])
    # The first tool-call turn is skipped even when an earlier call made none.
    first = recorded(student, [{'role': 'user', 'content': 'Hi'}], dict(role='assistant', content='Hello.'), 'Hello.<turn|>')
    (tmp_path / 'provider_logprobs.jsonl').write_text('\n'.join(map(json.dumps, [first] + rows)) + '\n')
    built = records.build_episode(tmp_path, student, FakeTeacher(teacher), skip_first_call=True)
    turns = {turn['call']: turn['span_weight'] for sequence in built['sequences'] for turn in sequence['turns']}
    assert set(turns[0]) == {1.} and set(turns[1]) == {0.} and set(turns[2]) == {1.}


@needs_tokenizers
def test_a_teacher_server_error_drops_the_turn_not_the_episode(tokenizers, tmp_path, monkeypatch):
    from urllib.error import HTTPError
    student, teacher = tokenizers
    monkeypatch.setattr(records.time, 'sleep', lambda seconds: None)
    class Failing(FakeTeacher):
        def score(self, prefix_ids, forced_ids):
            raise HTTPError('http://teacher/generate', 500, 'Internal Server Error', None, None)
    history = [{'role': 'system', 'content': 'You fix bugs.'}, {'role': 'user', 'content': 'Fix a.py'}]
    rows = [recorded(student, history, dict(role='assistant', content='Done.'), 'Done.<turn|>')]
    (tmp_path / 'provider_logprobs.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n')
    built = records.build_episode(tmp_path, student, Failing(teacher))
    assert built['stats']['excluded'] == {'teacher_error': 1} and built['sequences'] == []


def test_teacher_model_path_is_mounted_and_defaults_to_inkling():
    import run as opd_run
    o = dict(opd_run.DEFAULTS, rollout_gpu='GPU-x')
    assert o['teacher_model'] == str(opd_run.TEACHER_DIR)
    o['teacher_model'] = '/models/ckpt200'
    command = opd_run.teacher_command(o, 'teacher', Path('/runs/r'))
    assert '/models/ckpt200:/model:ro' in command and f'{opd_run.TEACHER_DIR}:/model:ro' not in command


def test_killing_a_trainer_ends_its_grandchildren(tmp_path):
    """`uv run` starts trainer.py as a child; killing only uv left r8's helper holding the rollout GPU."""
    import os
    import subprocess
    import time
    from run import Trainer
    pid_file = tmp_path / 'grandchild'
    command = ['sh', '-c', f'sleep 300 & echo $! > {pid_file}; wait']
    with (tmp_path / 'log').open('w') as log:
        trainer = Trainer(command, dict(os.environ), log, wait=False)
        for _ in range(100):
            if pid_file.exists() and pid_file.read_text().strip():
                break
            time.sleep(0.05)
        grandchild = int(pid_file.read_text())
        trainer.kill()
    time.sleep(0.2)
    state = subprocess.run(['ps', '-o', 'stat=', '-p', str(grandchild)], capture_output=True, text=True).stdout.strip()
    assert state in ('', 'Z'), state


def test_offpolicy_mix_is_lambda_on_policy_plus_one_minus_lambda_weighted_nll():
    """--lmbda: GKD's lambda L_on + (1 - lambda) L_off, L_off the weighted NLL of teacher target tokens."""
    torch.manual_seed(9)
    on_items = [sequence(torch.randint(2, 48, (n,)).tolist(), [(3, n)], seed=n) for n in (14, 11)]
    off_ids = [torch.randint(2, 48, (n,)).tolist() for n in (12, 17)]
    off_items = [dict(input_ids=ids, turns=[dict(start=4, stop=len(ids), weight=1 / (len(ids) - 4))]) for ids in off_ids]
    lmbda = 0.25
    mixed = tiny_learner()
    mixed.recipe['lmbda'] = lmbda
    reference = tiny_learner()
    reference.model.load_state_dict(mixed.model.state_dict())
    mixed.reset()
    for item in on_items:
        mixed.accumulate([alone(item)])
    for item in off_items:
        mixed.accumulate_offpolicy([alone(item)])
    # By hand: the on-policy gradient per token, and the NLL gradient of each off sequence per unit weight.
    reference.reset()
    for item in on_items:
        reference.accumulate([alone(item)])
    tokens = reference.group['tokens']
    on = [p.grad.clone() / tokens for p in reference.parameters]
    reference.optimizer.zero_grad(set_to_none=True)
    reference.model.train()
    nll = 0
    for item in off_items:
        ids = torch.tensor([item['input_ids']])
        logits = reference.model(input_ids=ids, use_cache=False).logits[0].float()
        logp = logits.log_softmax(-1)[3:len(item['input_ids']) - 1].gather(-1, ids[0, 4:, None])[:, 0]
        nll = nll - item['turns'][0]['weight'] * logp.sum()
    (nll / 2).backward()  # Two sequences, each weight 1 in total.
    expected = [lmbda * a + (1 - lmbda) * p.grad for a, p in zip(on, reference.parameters)]
    assert mixed.off_stats['off_weight'] == pytest.approx(2.0)
    assert mixed.off_stats['off_nll_sum'] == pytest.approx(nll.item(), rel=1e-5)
    mixed.recipe['clip_norm'] = 1e9
    before = [p.detach().clone() for p in mixed.parameters]
    lr = mixed.optimizer.param_groups[0]['lr']
    mixed.optimizer = torch.optim.SGD(mixed.parameters, lr=lr)
    result = mixed.step()
    assert result['lmbda'] == lmbda and result['off_nll_per_unit'] == pytest.approx(nll.item() / 2, rel=1e-5)
    for b, p, g in zip(before, mixed.parameters, expected):
        assert torch.allclose(b - p.detach(), lr * g, atol=1e-6, rtol=1e-4)
    assert mixed.off is None and mixed.off_stats == {}  # Reset with the group.


def test_teacher_episode_renders_as_student_turns_chained_with_unit_weight(tmp_path):
    """offpolicy.py: teacher calls in the student's template; a call extending the previous one shares its sequence."""
    import offpolicy
    if not (offpolicy.STUDENT / 'tokenizer.json').exists():
        pytest.skip('student tokenizer not on this machine')
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(offpolicy.STUDENT))
    tools = [dict(type='function', function=dict(name='run_command', description='Run a shell command.',
                                                    parameters=dict(type='object', properties=dict(command=dict(type='string')),
                                                                    required=['command'])))]
    first = dict(role='assistant', content=None, reasoning_content='private', tool_calls=[
        dict(id='c1', type='function', function=dict(name='run_command', arguments='{"command": "ls"}'))])
    history = [dict(role='system', content='Fix it.'), dict(role='user', content='Task: make tests pass.')]
    rows = [dict(request=dict(messages=history, tools=tools), response=dict(choices=[dict(message=first)])),
            dict(request=dict(messages=history + [first, dict(role='tool', tool_call_id='c1', content='a.py')], tools=tools),
                 response=dict(choices=[dict(message=dict(role='assistant', content='Done.'))]))]
    (tmp_path / 'provider_logprobs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    built = offpolicy.build_episode(tmp_path, tokenizer, tools, dict(enable_thinking=False))
    assert built['stats']['calls'] == 2 and built['stats']['excluded'] == {}
    [sequence] = built['sequences']
    assert len(sequence['turns']) == 2
    assert sum(t['weight'] * (t['stop'] - t['start']) for t in sequence['turns']) == pytest.approx(1.0)
    first_target = tokenizer.decode(sequence['input_ids'][sequence['turns'][0]['start']:sequence['turns'][0]['stop']])
    assert 'run_command' in first_target and 'ls' in first_target and 'private' not in tokenizer.decode(sequence['input_ids'])
    assert 'Done.' in tokenizer.decode(sequence['input_ids'][sequence['turns'][1]['start']:])


def test_own_episode_keeps_the_served_token_ids_and_drops_a_cut_off_turn(tmp_path):
    """offpolicy.build_own_episode: the student's own calls, chained by recorded prompt and output IDs."""
    import offpolicy

    def row(prompt, output, finish='tool_calls'):
        return dict(request={}, response=dict(prompt_token_ids=prompt, choices=[dict(finish_reason=finish, token_ids=output)]))
    rows = [row([1, 2, 3], [4, 5]), row([1, 2, 3, 4, 5, 6], [7], 'stop'),
            row([1, 2, 3, 4, 5, 6, 7, 8], [9] * 5, 'length'), row([20, 21], [22]), dict(request={}, response=None)]
    (tmp_path / 'provider_logprobs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    built = offpolicy.build_own_episode(tmp_path)
    assert built['stats']['calls'] == 3 and built['stats']['excluded'] == {'cut_off': 1, 'no_response': 1}
    chained, summary = built['sequences']
    assert chained['input_ids'] == [1, 2, 3, 4, 5, 6, 7]  # The second prompt extends the first prompt plus its output.
    assert [(t['start'], t['stop']) for t in chained['turns']] == [(3, 5), (6, 7)]
    assert summary['input_ids'] == [20, 21, 22] and [(t['start'], t['stop']) for t in summary['turns']] == [(2, 3)]
    assert sum(t['weight'] * (t['stop'] - t['start']) for s in built['sequences'] for t in s['turns']) == pytest.approx(1.0)


def test_mastery_sampler_repeats_easiest_verified_tasks_until_mastered():
    from external import MasterySampler
    verified = {f't{i}': i for i in range(10)}  # Teacher tool calls: t0 easiest.
    holdout = {'t9'}
    sampler = MasterySampler([list(verified)], width=3, review=1, holdout_slots=1, master=2, park_after=4)
    sampler.source = lambda: (verified, holdout)
    pool = set(verified)
    assert sampler.next(pool, 4) == ['t9', 't0', 't1', 't2']  # Holdout, then the active set (nothing mastered).
    assert sampler.next(pool, 4) == ['t9', 't0', 't1', 't2']  # The same tasks again.
    for _ in range(2):
        sampler.record('t0', True, 5)
    assert 't0' in sampler.state['mastered'] and 't0' not in sampler.state['active']
    sampler.record('t9', True, 3)  # Held out: graded, never part of mastery.
    assert sampler.state['holdout_results'] == [['t9', True, 3]] and 't9' not in sampler.state['history']
    assert sampler.next(pool, 5) == ['t9', 't0', 't1', 't2', 't3']  # Review t0; t3 joins the active set.
    assert sampler.state['active'] == ['t1', 't2', 't3']
    for _ in range(4):
        sampler.record('t1', False, 30)
    assert 't1' in sampler.state['parked']
    assert sampler.peek(pool, 5) == sampler.next(pool, 5)
    sampler.record('t0', False, 9)
    sampler.record('t0', False, 9)
    assert 't0' not in sampler.state['mastered']  # Forgotten: back among the fresh tasks.
    assert 't0' in sampler.next(pool, 6)
    stats = sampler.stats()
    assert stats['holdout']['solve_rate'] == 1.0 and stats['active']['parked'] == 1


def test_lmbda_zero_trains_on_teacher_episodes_alone_and_lowers_their_nll():
    """--lmbda 0 with no student data: each step is the NLL gradient of the teacher targets; repeated steps fit them."""
    torch.manual_seed(11)
    off_ids = [torch.randint(2, 48, (n,)).tolist() for n in (12, 17)]
    off_items = [dict(input_ids=ids, turns=[dict(start=4, stop=len(ids), weight=1 / (len(ids) - 4))]) for ids in off_ids]
    learner = tiny_learner()
    learner.recipe['lmbda'] = 0.
    for group in learner.optimizer.param_groups:
        group['lr'] = 1e-2
    losses = []
    for _ in range(12):
        learner.reset()
        for item in off_items:
            learner.accumulate_offpolicy([alone(item)])
        result = learner.step()
        assert result['supervised_tokens'] == 0 and 'skipped' not in result
        losses.append(result['off_nll_per_unit'])
    assert losses[-1] < losses[0] - 0.1 and all(b < a for a, b in zip(losses, losses[1:])), losses
    learner.reset()
    assert 'skipped' in learner.step()  # Nothing accumulated: no update.


def test_warmup_scales_the_learning_rate_linearly_over_the_first_steps():
    off = dict(input_ids=list(range(2, 14)), turns=[dict(start=4, stop=12, weight=1 / 8)])
    learner = tiny_learner()
    learner.recipe.update(lmbda=0., warmup=4)
    rates = []
    for _ in range(6):
        learner.reset()
        learner.accumulate_offpolicy([alone(off)])
        rates.append(learner.step()['lr'])
    assert rates == pytest.approx([learner.recipe['lr'] * f for f in (.25, .5, .75, 1, 1, 1)])


def test_off_coefficient_keeps_the_whole_on_policy_loss_beside_the_supervised_term():
    """--corrections-weight W at --lmbda 1: on-policy loss + W * NLL, here twice the step of lmbda 0.5 (0.5 each)."""
    torch.manual_seed(13)
    on = sequence(torch.randint(2, 48, (14,)).tolist(), [(3, 14)], seed=14)
    off = dict(input_ids=torch.randint(2, 48, (12,)).tolist(), turns=[dict(start=4, stop=12, weight=1 / 8)])
    steps = []
    for recipe in (dict(lmbda=0.5), dict(lmbda=1., off_coefficient=1.)):
        learner = tiny_learner()
        learner.recipe.update(recipe, clip_norm=1e9)
        learner.optimizer = torch.optim.SGD(learner.parameters, lr=1.)
        before = [p.detach().clone() for p in learner.parameters]
        learner.reset()
        learner.accumulate([alone(on)])
        learner.accumulate_offpolicy([alone(off)])
        assert learner.step()['off_coefficient'] == recipe.get('off_coefficient', 0.5)
        steps.append([b - p.detach() for b, p in zip(before, learner.parameters)])
    for half, whole in zip(*steps):
        assert torch.allclose(2 * half, whole, atol=1e-6, rtol=1e-4)


class CharTokenizer:
    """One token per character; an assistant turn shows its own thinking, as the student's template does."""
    def apply_chat_template(self, messages, tools=None, add_generation_prompt=False, tokenize=False, **kwargs):
        text = '[tools]' if tools else ''
        for m in messages:
            body = ''.join(p['text'] for p in m.get('content') or []) + ''.join(
                f"<{c['function']['name']}:{json.dumps(c['function']['arguments'], sort_keys=True)}>"
                for c in m.get('tool_calls') or [])
            if body == 'REWRITE':
                return 'another history'
            text += f"|{m['role']}:" + (f"(think {m['reasoning_content']})" if m.get('reasoning_content') else '') + body
        return text + ('|assistant:' if add_generation_prompt else '')

    def __call__(self, text, add_special_tokens=False):
        return dict(input_ids=[ord(c) for c in text])


def correction_rows(tokenizer, turns):
    """A student episode: the setup call, `turns` more tool calls and an answer, with the prompt IDs its server records."""
    import offpolicy
    run = lambda i: dict(role='assistant', content=None, reasoning_content=f'thought {i}', tool_calls=[
        dict(id=f'c{i}', type='function', function=dict(name='run_command', arguments=json.dumps(dict(command=f'step {i}'))))])
    messages, rows = [dict(role='system', content='Fix it.'), dict(role='user', content='Task.')], []
    for i in range(turns + 2):
        message = run(i) if i <= turns else dict(role='assistant', content='Done.')
        prompt = offpolicy.render(tokenizer, offpolicy.student_view(messages, offpolicy.KEYS + ('reasoning_content',)),
                                  ['tool'], {}, True)
        rows.append(dict(request=dict(messages=list(messages), tools=['tool'], parameters={}),
                         response=dict(prompt_token_ids=prompt, choices=[dict(message=message, finish_reason='tool_calls')])))
        messages += [message, dict(role='tool', tool_call_id=f'c{i}', content=f'out {i}')]
    return rows


def test_correction_calls_are_spread_over_the_tool_calls_after_the_setup_turn():
    import offpolicy
    rows = correction_rows(CharTokenizer(), 9) + [dict(request={}, response=None)]  # Calls 1..9 use a tool; 10 answers.
    assert offpolicy.pick_calls(rows, 4) == [2, 4, 6, 8] and offpolicy.pick_calls(rows, 1) == [5]
    assert offpolicy.pick_calls(rows, 9) == offpolicy.pick_calls(rows, 20) == list(range(1, 10))
    assert offpolicy.pick_calls(rows[:1], 4) == [] and offpolicy.pick_calls(rows, 0) == []


def test_corrections_put_the_teachers_turn_after_the_students_own_prompt(tmp_path):
    """offpolicy.build_corrections: one sequence per asked state, the student's recorded prompt IDs followed by the
    teacher's turn rendered for the student (with the teacher's thinking); an episode's corrections weigh 1 in total."""
    import offpolicy
    tokenizer = CharTokenizer()
    rows = correction_rows(tokenizer, 3)
    rows[3]['response']['prompt_token_ids'] = [7, 7]  # Not what the request renders to: the rendering is used.
    (tmp_path / 'provider_logprobs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    replies = [('run_command', 'step 1'), ('run_command', 'git grep x'), ('edit_file', 'git grep x')]  # The first: the student's own call.
    asked = []
    def ask(request):
        asked.append(request)
        name, command = replies[len(asked) - 1]
        return dict(finish_reason='tool_calls', message=dict(role='assistant', content='', reasoning_content='private', tool_calls=[
            dict(id='t', type='function', function=dict(name=name, arguments=json.dumps(dict(command=command))))]))
    built = offpolicy.build_corrections(tmp_path, tokenizer, ask, 3)
    assert asked == [rows[i]['request'] for i in (1, 2, 3)] and [c['call'] for c in built['calls']] == [1, 2, 3]
    assert len(built['sequences']) == 3
    for index, s, (name, command) in zip((1, 2, 3), built['sequences'], replies):
        [turn] = s['turns']
        prompt, text = s['input_ids'][:turn['start']], ''.join(map(chr, s['input_ids']))
        assert turn['stop'] == len(s['input_ids']) and 'private' in text[turn['start']:]
        assert prompt == ([ord(c) for c in text[:turn['start']]] if index == 3 else rows[index]['response']['prompt_token_ids'])
        assert text[:turn['start']].endswith(f'(think thought {index - 1})<run_command:{{"command": "step {index - 1}"}}>'
                                             f'|tool:out {index - 1}|assistant:')  # The student's own thinking stays.
        assert text[turn['start']:] == f'(think private)<{name}:{{"command": "{command}"}}>'
    assert sum(t['weight'] * (t['stop'] - t['start']) for s in built['sequences'] for t in s['turns']) == pytest.approx(1.0)
    stats = built['stats']
    assert (stats['requested'], stats['calls'], stats['excluded']) == (3, 3, {})
    assert (stats['prompt_recorded'], stats['prompt_rendered']) == (2, 1)
    assert (stats['tool_name_differs'], stats['arguments_differ']) == (1, 2)
    assert stats['target_tokens'] == sum(c['target_tokens'] for c in built['calls'])


def test_teacher_replies_that_cannot_be_targets_are_skipped_with_a_reason(tmp_path):
    import offpolicy
    from urllib.error import URLError
    tokenizer = CharTokenizer()
    (tmp_path / 'provider_logprobs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in correction_rows(tokenizer, 6)))
    call = lambda arguments: dict(role='assistant', content=None, tool_calls=[
        dict(id='t', type='function', function=dict(name='run_command', arguments=arguments))])
    replies = [(dict(role='assistant', content=' \n', reasoning_content='only thinking'), 'stop'),  # Empty.
               (dict(role='assistant', content='REWRITE'), 'stop'),  # Its rendering does not extend the prompt.
               (call('{"command": "ls'), 'tool_calls'), (call('{"command": "ls"}'), 'length'), URLError('refused'),
               (call('{"command": "pwd"}'), 'tool_calls')]
    def ask(request):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return dict(message=reply[0], finish_reason=reply[1])
    built = offpolicy.build_corrections(tmp_path, tokenizer, ask, 6)
    assert built['stats']['excluded'] == dict(empty_turn=1, not_an_extension=1, bad_arguments=1, cut_off=1, teacher_error=1)
    assert built['stats']['requested'] == 6 and built['stats']['calls'] == 1 and [c['call'] for c in built['calls']] == [6]
    [sequence] = built['sequences']
    assert ''.join(map(chr, sequence['input_ids'])).endswith('<run_command:{"command": "pwd"}>')
    assert sequence['turns'][0]['weight'] * (sequence['turns'][0]['stop'] - sequence['turns'][0]['start']) == pytest.approx(1.0)
    nothing = offpolicy.build_corrections(tmp_path, tokenizer, lambda request: dict(message=dict(content=''), finish_reason='stop'), 2)
    assert nothing['sequences'] == [] and nothing['stats']['excluded'] == dict(empty_turn=2)


def test_teacher_episode_keeps_its_thinking_and_gives_the_setup_turn_no_weight(tmp_path):
    """offpolicy.build_episode(thinking=True, skip_first=True): everything the teacher wrote is a target (its
    reasoning too, in the history as well); the first recorded call is context only. Without `thinking` no
    reasoning is rendered anywhere (r9-r12)."""
    import offpolicy
    tokenizer = CharTokenizer()
    rows = correction_rows(tokenizer, 2)  # Calls 0..2 and an answer.
    (tmp_path / 'provider_logprobs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    built = offpolicy.build_episode(tmp_path, tokenizer, ['tool'], {}, thinking=True, skip_first=True)
    [s] = built['sequences']
    text = ''.join(map(chr, s['input_ids']))
    targets = [text[t['start']:t['stop']] for t in s['turns']]
    assert targets == ['(think thought 1)<run_command:{"command": "step 1"}>',
                       '(think thought 2)<run_command:{"command": "step 2"}>', 'Done.']
    assert '(think thought 0)' in text[:s['turns'][0]['start']]  # The setup turn, thinking included, is history.
    assert sum(t['weight'] * (t['stop'] - t['start']) for t in s['turns']) == pytest.approx(1.0)
    plain = offpolicy.build_episode(tmp_path, tokenizer, ['tool'], {})
    assert 'think' not in ''.join(map(chr, plain['sequences'][0]['input_ids'])) and len(plain['sequences'][0]['turns']) == 4
    # free_opener: a call without a note before it gives no loss on the token that opens the call.
    free = offpolicy.build_episode(tmp_path, tokenizer, ['tool'], {}, free_opener=ord('<'))['sequences'][0]
    text = ''.join(map(chr, free['input_ids']))
    assert [text[t['start']:t['stop']] for t in free['turns']][1:] == [
        'run_command:{"command": "step 1"}>', 'run_command:{"command": "step 2"}>', 'Done.']
    assert sum(t['weight'] * (t['stop'] - t['start']) for t in free['turns']) == pytest.approx(1.0)
    noted = offpolicy.build_episode(tmp_path, tokenizer, ['tool'], {}, thinking=True, skip_first=True, free_opener=ord('<'))
    assert [(t['start'], t['stop']) for t in noted['sequences'][0]['turns']] == [(t['start'], t['stop']) for t in s['turns']]
    # free_close: the token that ends a note (and a newline right before it) gives no loss; the note's text does.
    cut = offpolicy.build_episode(tmp_path, tokenizer, ['tool'], {}, thinking=True, skip_first=True,
                                  free_close=(ord('1'), ord(')')))['sequences'][0]
    text = ''.join(map(chr, cut['input_ids']))
    assert [text[t['start']:t['stop']] for t in cut['turns']] == [
        '(think thought ', '<run_command:{"command": "step 1"}>', '(think thought 2', '<run_command:{"command": "step 2"}>',
        'Done.']
    assert sum(t['weight'] * (t['stop'] - t['start']) for t in cut['turns']) == pytest.approx(1.0)


def test_scaled_sources_add_each_coefficient_times_its_mean_nll():
    """accumulate_offpolicy(scale): the update is the on-policy loss plus, source by source, coefficient * mean NLL
    over the source's episodes (run.py --corrections-weight, --teacher-weight, --own-weight)."""
    torch.manual_seed(17)
    on = sequence(torch.randint(2, 48, (14,)).tolist(), [(3, 14)], seed=14)
    def episodes(lengths):
        return [dict(input_ids=torch.randint(2, 48, (n,)).tolist(), turns=[dict(start=4, stop=n, weight=1 / (n - 4))])
                for n in lengths]
    sources = [(0.3, episodes((12, 15))), (0.7, episodes((10,)))]

    def step(parts, coefficient=None):
        learner = tiny_learner()
        learner.recipe.update(lmbda=1., off_coefficient=coefficient, clip_norm=1e9)
        learner.optimizer = torch.optim.SGD(learner.parameters, lr=1.)
        before = [p.detach().clone() for p in learner.parameters]
        learner.reset()
        learner.accumulate([alone(on)])
        for scale, items in parts:
            for item in items:
                learner.accumulate_offpolicy([alone(item)], scale)
        result = learner.step()
        return [b - p.detach() for b, p in zip(before, learner.parameters)], result
    alone_on, _ = step([])
    singles = [step([(None, items)], coefficient)[0] for coefficient, items in sources]  # on + c * mean NLL.
    both, result = step([(coefficient / len(items), items) for coefficient, items in sources])
    for a, first, second, mixed in zip(alone_on, *singles, both):
        assert torch.allclose(first + second - a, mixed, atol=1e-6, rtol=1e-4)
    assert result['off_coefficient'] == pytest.approx(1.0) and result['grad_norm_on'] > 0 and result['grad_norm_off'] > 0
    learner = tiny_learner()
    learner.reset()
    learner.accumulate_offpolicy([alone(sources[0][1][0])], 0.5)
    with pytest.raises(ValueError):
        learner.accumulate_offpolicy([alone(sources[0][1][1])])


def test_shell_edit_turn_teaches_its_thinking_only(tmp_path):
    """offpolicy.build_episode(shell_edits=False): a teacher turn that writes a file through run_command keeps its
    thinking as the target and leaves the call out; other turns are whole; the chain of prompts is unbroken."""
    import offpolicy
    tokenizer = CharTokenizer()
    rows = correction_rows(tokenizer, 3)
    rows[2]['response']['choices'][0]['message']['tool_calls'][0]['function']['arguments'] = json.dumps(
        dict(command="python - <<'EOF'\nopen('a.py', 'w').write('x')\nEOF"))
    (tmp_path / 'provider_logprobs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    assert offpolicy.shell_edit(offpolicy.student_view([rows[2]['response']['choices'][0]['message']])[0])
    assert not offpolicy.shell_edit(offpolicy.student_view([rows[1]['response']['choices'][0]['message']])[0])
    built = offpolicy.build_episode(tmp_path, tokenizer, ['tool'], {}, thinking=True, shell_edits=False)
    [s] = built['sequences']
    text = ''.join(map(chr, s['input_ids']))
    targets = [text[t['start']:t['stop']] for t in s['turns']]
    assert targets[2] == '(think thought 2)' and targets[1] == '(think thought 1)<run_command:{"command": "step 1"}>'
    assert len(targets) == 5 and 'open(' in text  # The edit stays in the history of the later calls.
    whole = offpolicy.build_episode(tmp_path, tokenizer, ['tool'], {}, thinking=True)
    assert 'open(' in ''.join(map(chr, whole['sequences'][0]['input_ids']))[whole['sequences'][0]['turns'][2]['start']:whole['sequences'][0]['turns'][2]['stop']]
    bare = offpolicy.build_episode(tmp_path, tokenizer, ['tool'], {}, shell_edits=False)  # No thinking: no target.
    assert bare['stats']['excluded'] == {'shell_edit': 1} and len(bare['sequences'][0]['turns']) == 4


def test_source_cap_holds_a_supervised_source_to_the_on_policy_gradient():
    """Learner.cap_source: what a source added to the off-policy sum is scaled to at most cap * the on-policy
    gradient's norm (as it enters the update); an earlier source's part is left as it was."""
    torch.manual_seed(21)
    on = sequence(torch.randint(2, 48, (14,)).tolist(), [(3, 14)], seed=14)
    first = dict(input_ids=torch.randint(2, 48, (12,)).tolist(), turns=[dict(start=4, stop=12, weight=1 / 8)])
    second = dict(input_ids=torch.randint(2, 48, (10,)).tolist(), turns=[dict(start=4, stop=10, weight=1 / 6)])
    learner = tiny_learner()
    learner.reset()
    learner.accumulate([alone(on)])
    size = lambda grads: sum(g.double().square().sum().item() for g in grads if g is not None) ** 0.5
    on_norm = size([p.grad for p in learner.parameters]) / learner.group['tokens']
    learner.accumulate_offpolicy([alone(first)], 0.01)
    raw, factor = learner.cap_source(None, 1.0)
    assert factor == 1. and raw == pytest.approx(size(learner.off))  # Small: untouched.
    before = [None if g is None else g.clone() for g in learner.off]
    learner.accumulate_offpolicy([alone(second)], 1000.)
    raw, factor = learner.cap_source(before, 0.5)
    gain = [None if g is None else g - b for g, b in zip(learner.off, before)]
    assert factor < 1 and size(gain) == pytest.approx(0.5 * on_norm, rel=1e-4) and raw * factor == pytest.approx(size(gain), rel=1e-4)
    assert learner.cap_source(before, None) == (pytest.approx(size(gain), rel=1e-6), 1.)


def test_lmbda_scales_the_on_policy_gradient_when_it_stands_alone():
    """recipe lmbda_always: an update without an off-policy sum still weighs the on-policy gradient by lmbda
    (without it that update entered at weight 1)."""
    torch.manual_seed(23)
    on = sequence(torch.randint(2, 48, (14,)).tolist(), [(3, 14)], seed=14)
    steps = []
    for recipe in (dict(lmbda=1.), dict(lmbda=0.25, lmbda_always=True), dict(lmbda=0.25)):
        learner = tiny_learner()
        learner.recipe.update(recipe, clip_norm=1e9)
        learner.optimizer = torch.optim.SGD(learner.parameters, lr=1.)
        before = [p.detach().clone() for p in learner.parameters]
        learner.reset()
        learner.accumulate([alone(on)])
        learner.step()
        steps.append([b - p.detach() for b, p in zip(before, learner.parameters)])
    for whole, scaled, old in zip(*steps):
        assert torch.allclose(0.25 * whole, scaled, atol=1e-7, rtol=1e-4) and torch.allclose(whole, old, atol=1e-7, rtol=1e-4)


def test_shaped_reward():
    from run import shaped_reward
    assert shaped_reward(False, 5, 10, 0.5, 0.25) == 0.
    assert shaped_reward(False, 200, 10, 0.5, 0.25) == 0.
    assert shaped_reward(True, 8, 10, 0.5, 0.25) == 1.
    assert shaped_reward(True, 20, 10, 0.5, 0.25) == 0.5
    assert shaped_reward(True, 200, 10, 0.5, 0.25) == 0.25
    assert shaped_reward(True, 30, None, 0.5, 0.25) == 1.
    assert shaped_reward(True, 30, 10, 0., 0.25) == 1.


def test_overrun_penalty():
    from run import overrun_penalty
    assert overrun_penalty(13, 10, 0.5) == 0.
    assert overrun_penalty(5, 10, 0.5) == 0.
    assert abs(overrun_penalty(30, 10, 0.5) + 0.5) < 1e-9
    assert overrun_penalty(200, 10, 0.5) == -0.5
    assert abs(overrun_penalty(21.5, 10, 0.5) + 0.25) < 1e-9
    assert overrun_penalty(200, None, 0.5) == 0. and overrun_penalty(200, 10, 0.) == 0.


def test_call_phase_and_similarity():
    from run import call_phase, phase_similarity
    run = lambda c: call_phase('run_command', {'command': '. /tmp/w && ' + c})
    assert run("sed -n '1,80p' a.py") == 'R' and run('grep -rn x src/') == 'R'
    assert run("sed -i 's/a/b/' a.py") == 'W' and run("python - <<'EOF'\nopen(p,'w').write(s)\nEOF") == 'W'
    assert run("cat > tests/test_x.py <<'EOF'\nx\nEOF") == 'W' and run("cat > /tmp/probe.py <<'EOF'\nx\nEOF\npython /tmp/probe.py") == 'T'
    assert run('timeout 300 python -m pytest -xq tests/') == 'T'
    assert call_phase('edit_file', {'path': 'a.py'}) == 'W' and call_phase('submit_patch', {}) == 'S'
    assert phase_similarity('RWTS', 'RWTS') == 1. and phase_similarity('', '') == 1.
    assert phase_similarity('RWTS', 'R') == 0.25 and phase_similarity('RTWS', 'RWTS') == 0.5


def test_base_task_of_repeated_rollout_labels():
    from run import base_task
    assert base_task('fastapi_5077') == 'fastapi_5077'
    assert base_task('fastapi_5077@r3') == 'fastapi_5077'


def test_failures_differ_by_length_within_the_budget():
    from run import overrun_penalty
    assert overrun_penalty(10, 10, 0.5, start=1.0, end=1.3) == 0.
    assert -0.5 < overrun_penalty(12, 10, 0.5, start=1.0, end=1.3) < 0.
    assert abs(overrun_penalty(13, 10, 0.5, start=1.0, end=1.3) + 0.5) < 1e-9


PATCH = '''diff --git a/pkg/core.py b/pkg/core.py
--- a/pkg/core.py
+++ b/pkg/core.py
@@ -10,3 +10,4 @@ def parse(value):
+    x = 1
@@ -40,3 +41,4 @@ class Loader:
+    y = 2
diff --git a/tests/test_core.py b/tests/test_core.py
@@ -1,1 +1,2 @@ def test_parse():
+    assert 1
'''


def test_hint_names_the_teachers_files_then_functions_never_tests():
    from run import patch_locations, task_hint
    files, functions = patch_locations(PATCH)
    assert files == ['pkg/core.py'] and functions == {'pkg/core.py': ['parse', 'Loader']}
    assert task_hint(PATCH, 0) == '' and task_hint('', 2) == ''
    one, two = task_hint(PATCH, 1), task_hint(PATCH, 2)
    assert '`pkg/core.py`' in one and 'parse' not in one and 'test_core' not in one
    assert '`parse` in `pkg/core.py`' in two and '`Loader`' in two


def test_partial_credit_orders_failures():
    from run import partial_credit
    log = '=== short test summary info ===\nFAILED t.py::a\n1 failed, 3 passed in 0.1s'
    nothing = partial_credit('', PATCH, log)
    wrong_file = partial_credit('diff --git a/pkg/other.py b/pkg/other.py\n', PATCH, log)
    right_file = partial_credit('diff --git a/pkg/core.py b/pkg/core.py\n', PATCH, log)
    assert nothing == pytest.approx(0.3 * 0.75)
    assert nothing < wrong_file < right_file <= 1.
    assert partial_credit('diff --git a/tests/test_core.py b/tests/test_core.py\n', PATCH, '') == 0.  # Tests only.


def test_hint_level_rises_on_all_failed_and_falls_on_half_solved():
    from run import hint_level
    assert hint_level(0, 0, 4) == 1 and hint_level(1, 0, 4) == 2 and hint_level(2, 0, 4) == 3 and hint_level(3, 0, 4) == 3
    assert hint_level(2, 2, 4) == 1 and hint_level(1, 1, 4) == 1 and hint_level(0, 4, 4) == 0
    assert hint_level(1, 0, 1) == 1  # One attempt says nothing.


def test_overrun_is_free_to_twice_the_teacher_then_grows_to_the_budget():
    from run import overrun_penalty
    end = 200 / 10
    assert overrun_penalty(20, 10, 0.5, start=2.0, end=end) == 0.
    assert overrun_penalty(110, 10, 0.5, start=2.0, end=end) == pytest.approx(-0.25)
    assert overrun_penalty(200, 10, 0.5, start=2.0, end=end) == pytest.approx(-0.5)


@needs_tokenizers
def test_sampled_calls_are_scored_alone_and_weighted_up(tokenizers, tmp_path):
    """records.build_episode(sample_calls=K): K of the episode's calls are scored, each weight times calls/K."""
    student, teacher = tokenizers
    first = tool('run_command', command='cat a.py')
    first['tool_calls'][0].update(id='c1', type='function')
    history = [{'role': 'system', 'content': 'You fix bugs.'}, {'role': 'user', 'content': 'Fix a.py'}]
    later = history + [first, {'role': 'tool', 'tool_call_id': 'c1', 'content': '{"stdout": "x = 1"}'}]
    call_text = '<|tool_call>call:run_command{command:<|"|>cat a.py<|"|>}<tool_call|><|tool_response>'
    rows = [recorded(student, history, first, call_text), recorded(student, later, first, call_text)]
    (tmp_path / 'provider_logprobs.jsonl').write_text('\n'.join(map(json.dumps, rows)) + '\n')
    plain = records.build_episode(tmp_path, student, FakeTeacher(teacher))
    one = records.build_episode(tmp_path, student, FakeTeacher(teacher), sample_calls=1)
    turns = [t for s in one['sequences'] for t in s['turns']]
    assert len(turns) == 1 and one['stats']['aligned_calls'] == 1
    same = next(t for s in plain['sequences'] for t in s['turns'] if t['call'] == turns[0]['call'])
    assert turns[0]['span_weight'] == [2. * w for w in same['span_weight']]
    assert records.build_episode(tmp_path, student, FakeTeacher(teacher), sample_calls=5)['sequences'] == plain['sequences']


def test_hint_level_three_shows_part_of_the_fix_never_tests():
    from run import task_hint
    three = task_hint(PATCH, 3)
    assert '```diff' in three and '+    x = 1' in three and 'y = 2' not in three  # First half of two hunks.
    assert 'assert 1' not in three


def test_repeated_read_with_nothing_changed_is_wasted():
    from records import wasted_calls
    calls = [dict(index=i, message=dict(tool_calls=[dict(function=dict(name='read_file', arguments='{"path": "a"}'))]))
             for i in range(3)]
    assert wasted_calls(calls) == {1, 2}


def test_without_teacher_the_reward_is_the_only_advantage():
    from records import unscored_call, reweight
    call = dict(problem=None, output_ids=[5, 6, 7], behavior_logp=[-0.1, -2.0, -0.5])
    scored = unscored_call(call)
    assert scored['token_span'] == [0, 1, 2] and scored['span_weight'] == [1.] * 3
    turn = dict(token_span=scored['token_span'], teacher_span_logp=scored['teacher_span_logp'],
                span_weight=scored['span_weight'], behavior_logp=call['behavior_logp'])
    reweight([dict(turns=[turn])], 1., 0.3)
    assert [t - b for t, b in zip(turn['teacher_span_logp'], call['behavior_logp'])] == pytest.approx([0.3] * 3)
    with pytest.raises(Exception):
        unscored_call(dict(call, problem='no_response'))


def test_analyzer_skills_lead_the_hint_and_locations_come_later():
    from run import task_hint
    skills = '- Reproduce the issue first.\n- Check with a script, then finish.'
    one, two, three = (task_hint(PATCH, level, skills) for level in (1, 2, 3))
    assert one.startswith('Advice for this task:\n- Reproduce') and 'core.py' not in one
    assert '`parse` in `pkg/core.py`' in two and '```diff' not in two
    assert '```diff' in three and task_hint(PATCH, 0, skills) == ''


def test_analyzer_request_and_skills():
    from run import analyzer_request, parse_skills, render_attempt
    step = lambda i: dict(source='agent', message=f'note {i}', tool_calls=[dict(function_name='run_command',
                          arguments=dict(command=f'grep {i}'))], observation=dict(content='x' * 900))
    trajectory = dict(steps=[dict(source='user', message='ISSUE TEXT')] + [step(i) for i in range(60)])
    short = render_attempt(trajectory, 4000)
    assert 'steps omitted' in short and '[1] note: note 0' in short and 'grep 59' in short and len(short) < 7000
    request = analyzer_request(trajectory, 12, [(trajectory, 200, False), (trajectory, 90, True)])
    user = request['messages'][1]['content']
    assert 'ISSUE TEXT' in user and 'REFERENCE ATTEMPT (solved, 12 tool calls)' in user
    assert 'ATTEMPT 1 (not solved, 200 tool calls)' in user and 'ATTEMPT 2 (solved only after 90 tool calls)' in user
    assert parse_skills('Sure:\n- a\n  - b\nno\n- c\n- d\n- e\n- f\n- g') == '- a\n- b\n- c\n- d\n- e\n- f'
    assert parse_skills(None) == ''


def test_late_reads_only_reads_past_the_threshold():
    from records import late_reads
    def call(i, name, command=''):
        arguments = json.dumps(dict(command=command) if command else dict(path='a.py'))
        return dict(index=i, message=dict(tool_calls=[dict(function=dict(name=name, arguments=arguments))]))
    calls = [call(0, 'read_file'), call(1, 'run_command', 'grep x'), dict(index=2, message=dict(content='thinking')),
             call(3, 'run_command', 'sed -n 1,5p a.py'), call(4, 'edit_file'), call(5, 'run_command', "sed -i 's/a/b/' a.py"),
             call(6, 'submit_patch'), call(7, 'read_file')]
    assert late_reads(calls, 2) == {3, 7}
    assert late_reads(calls, 0) == {0, 1, 3, 7}


def test_skills_naming_the_teachers_files_or_definitions_are_dropped():
    from run import general_skills, task_hint
    skills = ('- Grep for `parse` and read it.\n- Open core.py first.\n- Read pkg/core.py.\n- Find the Loader class.\n'
              '- Fix how fields_set is built.\n- Call parse() on the input.\n- Grep for parse, then read it.\n'
              '- Grep once for the error text, then edit.\n- Check with a short script, then submit_patch at once.')
    assert general_skills(skills, PATCH) == '- Grep once for the error text, then edit.\n' \
                                            '- Check with a short script, then submit_patch at once.'
    assert task_hint(PATCH, 1, '- Read pkg/core.py.') == task_hint(PATCH, 1)  # Nothing general left: files hint.


def test_hindsight_submit_finds_the_first_clean_run_after_the_last_edit(tmp_path):
    from records import hindsight_submit, reweight
    def call(index, name, arguments, result_after=None):
        return dict(call_id=f'c{index}', request=dict(messages=[], parameters={}), response=dict(
            prompt_token_ids=[1, 2, index + 3], choices=[dict(message=dict(content='', tool_calls=[dict(
                id=f't{index}', type='function', function=dict(name=name, arguments=json.dumps(arguments)))]),
                token_ids=[7, 8], logprobs=dict(content=[dict(logprob=-.1), dict(logprob=-.2)]),
                finish_reason='tool_calls')]))
    rows = [call(0, 'run_command', dict(command='grep -n x a.py')),
            call(1, 'edit_file', dict(filepath='a.py', old_string='x', new_string='y')),
            call(2, 'run_command', dict(command='python /tmp/probe.py')),
            call(3, 'run_command', dict(command='sed -n 1,5p a.py')),
            call(4, 'run_command', dict(command='sed -n 6,9p a.py')),
            call(5, 'run_command', dict(command='grep y a.py'))]
    results = {2: 'Traceback: boom\n[exit 1]', 3: 'ok\n[exit 0]', 4: 'more\n[exit 0]', 5: 'y\n[exit 0]'}
    for index, row in enumerate(rows):  # Each request shows the tool result of the call before it.
        if index - 1 in results:
            row['request']['messages'] = [dict(role='assistant', content=''), dict(role='tool', content=results[index - 1])]
    (tmp_path / 'provider_logprobs.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return dict(input_ids=[42] * 5)
    prompt, target, index = hindsight_submit(tmp_path, Tok())
    assert index == 4 and prompt == [1, 2, 7] and target == [42] * 5  # The state after call 3 ran clean.
    turn = dict(token_span=[0, 1], teacher_span_logp=[0., 0.], span_weight=[3., 3.], hindsight=True)
    other = dict(token_span=[0], teacher_span_logp=[-1.], span_weight=[1.])
    reweight([dict(turns=[turn, other])], 2., .5)
    assert turn['span_weight'] == [3., 3.] and turn['teacher_span_logp'] == [0., 0.]
    assert other['span_weight'] == [2.] and other['teacher_span_logp'] == [-.5]
