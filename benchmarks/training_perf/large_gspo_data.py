"""31B GSPO prompts with the established correctness/format/Brier reward.

The original two LongBench documents and crop/token-mask implementation stay
fixed. Gold labels enter only the reward function, never the prompt.
"""
import math
import re
from types import FunctionType

INSTRUCTION = (
    'Read the document and answer the multiple-choice question. First give a brief '
    'explanation using evidence from the document (at most 150 words). Then give one '
    'line of probability percentages for all four choices, summing to 100, exactly '
    'in this form: "Probabilities: A=25%, B=25%, C=25%, D=25%" (use your own estimates). '
    'Finally finish with a separate line exactly "Answer: X", where X is A, B, C, or D.\n\nDocument:\n'
)
ANSWER = re.compile(r'(?im)^\s*(?:final\s+)?answer\s*:\s*([ABCD])\b')
PROBABILITIES = re.compile(
    r'(?im)^\s*Probabilities:\s*A\s*=\s*([^\s%,]+)%\s*,\s*'
    r'B\s*=\s*([^\s%,]+)%\s*,\s*C\s*=\s*([^\s%,]+)%\s*,\s*'
    r'D\s*=\s*([^\s%,]+)%\s*$')


def pack(row, tokenizer):
    from common import pack as original
    bound = FunctionType(original.__code__, {**original.__globals__, 'INSTRUCTION': INSTRUCTION},
        original.__name__, original.__defaults__, original.__closure__)
    return bound(row, tokenizer)


def components(text, gold):
    answers = ANSWER.findall(text)
    correctness = float(bool(answers) and answers[-1] == gold)
    formatting = .1 * bool(answers)
    calibration = 0.
    matches = PROBABILITIES.findall(text)
    if len(matches) == 1:
        try:
            percentages = [float(x) for x in matches[0]]
        except ValueError:
            percentages = []
        if (len(percentages) == 4 and all(math.isfinite(p) and 0 <= p <= 100 for p in percentages)
                and math.isclose(sum(percentages), 100, rel_tol=0, abs_tol=1e-6)):
            probabilities = [p / sum(percentages) for p in percentages]
            calibration = .25 * (1 - .5 * sum((p - float(letter == gold)) ** 2
                for letter, p in zip('ABCD', probabilities, strict=True)))
    return dict(correctness=correctness, formatting=formatting, calibration=calibration)


def reward(completions, answer, **kwargs):
    return [sum(components(text, gold).values()) for text, gold in zip(completions, answer, strict=True)]
