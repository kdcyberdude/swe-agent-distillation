"""Validate a constructed fixed deadline without requiring exact float subtraction."""


def fixed_window_seconds(begin, end, expected):
    if end != begin+expected:
        raise ValueError('Campaign did not reach its declared fixed deadline')
    if round(end*1_000_000_000)-round(begin*1_000_000_000) != expected*1_000_000_000:
        raise ValueError('Fixed deadline does not span the declared integer nanoseconds')
    return expected
