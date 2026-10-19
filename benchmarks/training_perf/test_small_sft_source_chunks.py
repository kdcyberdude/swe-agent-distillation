"""Private chunk replacement preserves cache grouping, math and transport."""
import ast
import importlib.util
import inspect
from pathlib import Path
from types import SimpleNamespace

import torch

from benchmarks.training_perf import small_sft_source_chunks as candidate

HERE = Path(__file__).resolve().parent


def test_private_binding_changes_only_chunk_policy_and_keeps_math():
    parent = candidate.build()
    bank = parent.load(HERE/'research/small_sft_util50_bank12_binding.py','source_chunk_bank')
    original = inspect.getsource(bank.base.binding.__wrapped__)
    changed = inspect.getsource(bank.binding.__wrapped__)
    assert changed == candidate.rewrite(original)
    assert bank.binding is not bank.base.binding
    assert parent._configure_math is candidate.current.current.configure_math
    chunk = next(node for node in ast.parse(changed).body[0].body if isinstance(node,ast.FunctionDef) and node.name=='chunk')
    for sm89 in (False,True):
        scope = dict(sm89=sm89)
        exec(compile(ast.Module(body=[chunk],type_ignores=[]),'chunk_policy','exec'),scope)
        for width in (6144,12288):
            assert scope['chunk'](SimpleNamespace(gate_proj=SimpleNamespace(weight=SimpleNamespace(shape=(width,1536)))))==16384
    assert candidate.binding.__wrapped__.__globals__['build'] is candidate.build


def test_ragged_chunk_boundaries_keep_original_int8_groups_and_budget():
    generator = torch.Generator().manual_seed(51)
    value = torch.randn((1,2103,6144),generator=generator,dtype=torch.bfloat16)

    def pack(chunk):
        codes,scales = [],[]
        for part in value.split(chunk,1):
            groups = part.float().reshape(-1,256)
            maximum = groups.abs().amax(-1)
            scale = torch.where(maximum>0,maximum/127,1)
            codes.append((groups/scale[:,None]).round().clamp(-127,127).to(torch.int8))
            scales.append(scale)
        return torch.cat(codes),torch.cat(scales)

    original,changed = pack(2048),pack(16384)
    assert all(torch.equal(a,b) for a,b in zip(original,changed))
    assert all((rows*width)%256==0 for rows in (2048,8192,16384,2103) for width in (6144,12288))
    assert 15*(32768-12288)*12480 < 4*2**30
    assert 15*(32768+12288)*12480 < 10*2**30


def test_worker_retains_current_recipe_and_peer_rows(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    spec = importlib.util.spec_from_file_location('source_chunks_worker',HERE/'small_sft_source_chunks_run.py')
    worker = importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    assert changed.replace("'../small_sft_source_chunks.py'","'../small_sft_selective_schedule.py'",1)==worker.parent.rewrite(source)
    compile(changed,'source_chunk_worker','exec')
    parent = candidate.build()
    bank = parent.load(HERE/'research/small_sft_util50_bank12_binding.py','source_chunk_transport')
    assert 'dist.get_rank(),8192' in inspect.getsource(bank.binding.__wrapped__)
    assert 'rank,12288' in inspect.getsource(bank.selected)
