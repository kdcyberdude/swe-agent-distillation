"""All-device RMS/R12288 with warmup-validated static MLP replay support."""
from types import SimpleNamespace

import small_sft62_static_replay_model as original
from small_sft62_sustained_worker import replace_exact

parent = original.parent


def rewrite(source):
    return replace_exact(original.rewrite(source), [
        ("'../small_sft62_static_replay_cache.py'","'../small_sft62_warm_replay_cache.py'")])


def source():
    return original.source()


if __name__ == '__main__':
    exec(compile(source(),__file__+':model','exec'),
         {**globals(),'parent':SimpleNamespace(rewrite=rewrite)})
