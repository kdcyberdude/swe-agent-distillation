"""Explicit numeric-only capacity service; no native training capture hooks."""
import os

if 'GRPO_SINGLE5090_CAPACITY' in os.environ:
    try:
        from single5090_capacity_numeric_v1 import install
        install()
    except BaseException as error:
        os.write(2, f'SINGLE5090CAPACITY32KV1 numeric activation failed: {type(error).__name__}: {error}\n'.encode())
        os._exit(86)
