"""One pinned LongBench-v2 cohort, represented as real near-32K RL prompts.

The same ordered original rows are used by every model. Only the document is
cropped, using its real beginning and end; questions/options remain complete.
This is a throughput training slice, not the official LongBench evaluation.
"""
import hashlib
import math
import json
from collections.abc import Mapping
from pathlib import Path
import re

CONTEXT = 32768
COMPLETION = 1024
PROMPT_MAX = CONTEXT - COMPLETION
# The observed TRL Llama route adds56 tokens after preparing the chat template.
# Retain room for that route; generation still checks the actual tensor shape.
PACK_MAX = PROMPT_MAX - 256
PROMPT_MIN = 30720
DATASET = Path('/input/longbench_subset.jsonl')
INSTRUCTION = 'Read the document and answer the multiple-choice question. First give a brief explanation using evidence from the document (at most 150 words). Then give one line of probability percentages for all four choices, summing to 100, exactly in this form: "Probabilities: A=25%, B=25%, C=25%, D=25%" (use your own estimates). Finally finish with a separate line exactly "Answer: X", where X is A, B, C, or D.\n\nDocument:\n'
ANSWER = re.compile(r'(?im)^\s*(?:final\s+)?answer\s*:\s*([ABCD])\b')


def completion_text(completion):
    if isinstance(completion, str):
        return completion
    text = completion[-1]['content']
    if isinstance(text, str):
        return text
    return '\n'.join(block['text'] for block in text if block.get('type') == 'text')


def mcqa_correctness(completions, answer, **kwargs):
    values = []
    for completion, expected in zip(completions, answer):
        matches = ANSWER.findall(completion_text(completion))
        values.append(float(bool(matches) and matches[-1] == expected))
    return values


def mcqa_format(completions, **kwargs):
    return [0.1 * bool(ANSWER.search(completion_text(x))) for x in completions]



OBJECTIVE_ADMITTED = True
CALIBRATION_WEIGHT = 0.25
PROBABILITIES = re.compile(
    r'(?im)^\s*Probabilities:\s*A\s*=\s*([^\s%,]+)%\s*,\s*'
    r'B\s*=\s*([^\s%,]+)%\s*,\s*C\s*=\s*([^\s%,]+)%\s*,\s*'
    r'D\s*=\s*([^\s%,]+)%\s*$')


def probability_vector(text):
    matches = PROBABILITIES.findall(text)
    if len(matches) != 1:
        return None
    try:
        percentages = [float(value) for value in matches[0]]
    except ValueError:
        return None
    if not all(math.isfinite(value) and 0 <= value <= 100 for value in percentages):
        return None
    total = sum(percentages)
    if not math.isclose(total, 100, rel_tol=0, abs_tol=1e-6):
        return None
    # Normalize accepted rounding error, so the score's vector is on the simplex.
    return [value / total for value in percentages]


def brier_score(probabilities, gold):
    return 1 - 0.5 * sum((probability - float(letter == gold)) ** 2
                        for letter, probability in zip('ABCD', probabilities, strict=True))


def mcqa_calibration(completions, answer, **kwargs):
    values = []
    for completion, gold in zip(completions, answer, strict=True):
        probabilities = probability_vector(completion_text(completion))
        values.append(0.0 if probabilities is None else CALIBRATION_WEIGHT * brier_score(probabilities, gold))
    return values


def pack_row(row, tokenizer):
    text_tokenizer = getattr(tokenizer, 'tokenizer', tokenizer)
    original = row['context']
    ids = text_tokenizer.encode(original, add_special_tokens=False)
    suffix = '\n\nQuestion: '+row['question']+'\n'+ '\n'.join(
        letter+'. '+row['choice_'+letter] for letter in 'ABCD')

    def represent(keep):
        if keep >= len(ids):
            document = original
        else:
            front = (keep+1)//2
            document = (text_tokenizer.decode(ids[:front], skip_special_tokens=False)
                + '\n[Middle of document omitted to fit the context window.]\n'
                + text_tokenizer.decode(ids[-(keep-front):], skip_special_tokens=False))
        messages = [{'role': 'user', 'content': INSTRUCTION+document+suffix}]
        encoded = tokenizer.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True)
        if hasattr(encoded, 'tolist'):
            encoded = encoded.tolist()
        if isinstance(encoded, Mapping):
            encoded = encoded['input_ids']
        if encoded and isinstance(encoded[0], list):
            encoded = encoded[0]
        return messages, len(encoded)

    low, high = 1, min(len(ids), PACK_MAX)
    best = None
    while low <= high:
        keep = (low+high)//2
        messages, count = represent(keep)
        if count <= PACK_MAX:
            best = messages, count, keep
            low = keep+1
        else:
            high = keep-1
    if best is None or not PROMPT_MIN <= best[1] <= PROMPT_MAX:
        raise ValueError('Selected natural document cannot fill the required prompt range: '+row['_id'])
    messages, count, keep = best
    packed = dict(prompt=messages, answer=row['answer'], original_id=row['_id'])
    audit = dict(id=row['_id'], original_document_tokens=len(ids), retained_document_tokens=keep,
        actual_prompt_tokens=count, maximum_completion_tokens=COMPLETION,
        maximum_combined_tokens=count+COMPLETION, padding_tokens_added=0,
        original_row_sha256=hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest(),
        rendered_prompt_sha256=hashlib.sha256(messages[0]['content'].encode()).hexdigest())
    return packed, audit


def prepare_dataset(scope, tokenizer, model, result):
    from datasets import Dataset

    raw = DATASET.read_bytes()
    rows = [json.loads(line) for line in raw.decode().splitlines() if line]
    if not rows or len({row['_id'] for row in rows}) != len(rows):
        raise ValueError('A nonempty pinned cohort with unique original IDs is required')
    packed, audits = [], []
    for row in rows:
        example, audit = pack_row(row, tokenizer)
        audit['retained_document_token_fraction'] = audit['retained_document_tokens']/audit['original_document_tokens']
        if audit['retained_document_token_fraction'] < 0.9:
            raise ValueError('The minimal-crop cohort must retain at least90% of the original document tokens: '+row['_id'])
        packed.append(example)
        audits.append(audit)
    scope.update(dataset=Dataset.from_list(packed), maximum_length=PROMPT_MAX,
        max_completion_length=COMPLETION, mcqa_correctness=mcqa_correctness,
        mcqa_format=mcqa_format, mcqa_calibration=mcqa_calibration,
        REWARD_NAMES=['mcqa_correctness', 'mcqa_format', 'mcqa_calibration'])
    args = scope['training_args']
    args.max_steps = 100000
    args.warmup_ratio = 0.0
    args.warmup_steps = 2
    args.lr_scheduler_type = 'constant_with_warmup'
    args.max_completion_length = COMPLETION
    if hasattr(args, 'max_prompt_length'):
        args.max_prompt_length = PROMPT_MAX
    # Native eight-way groups combine all three common task rewards before
    # the unchanged trainer computes normalized advantages.
    args.num_generations = 8
    args.gradient_accumulation_steps = 8
    args.steps_per_generation = 8
    args.generation_batch_size = 8
    args.num_iterations = 1
    args.loss_type = 'grpo'
    args.beta = 0.0
    args.mask_truncated_completions = False
    args.temperature = 1.0
    args.top_p = 1.0
    args.top_k = 0
    args.seed = 3407
    args.shuffle_dataset = False
    result['common_dataset'] = dict(name='zai-org/LongBench-v2',
        revision='2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9',
        subset_sha256=hashlib.sha256(raw).hexdigest(), ordered_ids=[row['_id'] for row in rows],
        context_window=CONTEXT, LoRA_rank=32, prompt_token_range=[PROMPT_MIN, PROMPT_MAX],
        completion_budget=COMPLETION, template_augmentation_allowance=256, KL_beta=0.0, rows=audits,
        prompt_protocol='Brief evidence first, probability percentages A/B/C/D, then terminal Answer; binary correctness/format plus0.25 Brier calibration.',
        objective_admitted=OBJECTIVE_ADMITTED, calibration_weight=CALIBRATION_WEIGHT,
        reward_functions=['mcqa_correctness', 'mcqa_format', 'mcqa_calibration'],
        minimum_original_document_token_retention=0.9,
        instruction_sha256=hashlib.sha256(INSTRUCTION.encode()).hexdigest(),
        sampling=dict(num_generations=8, gradient_accumulation_steps=8,
            steps_per_generation=8, temperature=1.0, top_p=1.0, top_k=0,
            rationale='Larger native GRPO groups and unrestricted nucleus sampling; '
                'same binary correctness and format rewards, no forced answers or group filtering.'),
        scope='Training throughput slice; model-specific middle cropping of the same original documents. '
            'No padding, duplicate filler, synthetic text or official held-out accuracy claim.')
    return scope['dataset']
