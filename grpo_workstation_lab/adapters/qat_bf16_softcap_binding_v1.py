"""Select the same score arithmetic for no-update replay and serial updates."""

from contextlib import contextmanager
import qat_bf16_softcap_logprobs_v1 as arithmetic


@contextmanager
def bind(resum):
    previous = resum.selected_logprobs
    resum.selected_logprobs = arithmetic.selected_logprobs
    try:
        yield
    finally:
        resum.selected_logprobs = previous
