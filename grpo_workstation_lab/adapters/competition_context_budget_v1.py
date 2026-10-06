"""Competition request budget, including prompt, reasoning and output tokens."""

TOTAL_TOKENS = 32768


def output_budget(prompt_tokens, requested_output_tokens):
    if (type(prompt_tokens) is not int or not 1 <= prompt_tokens < TOTAL_TOKENS
            or type(requested_output_tokens) is not int or requested_output_tokens < 1):
        raise ValueError("A request needs prompt tokens and generation room inside 32768 total tokens")
    return min(requested_output_tokens, TOTAL_TOKENS - prompt_tokens)
