"""Reuse exact KV owner facts against the new graph entry; no live calls."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import attention_inner_FW_VJP_graph_component_v1 as component
import launch_attention_inner_FW_VJP_graph_component_parent_v1 as parent
import qat_bf16_context32k_backward_v5 as ownership

original_fixture = Path(__file__).with_name('test_kv_accumulator8767_BCB_v1_peer_owner.py')
tree = ast.parse(original_fixture.read_text())
node = next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == 'PeerOwner')
changes = {'packet': 0, 'port': 0}
for value in ast.walk(node):
    if isinstance(value, ast.Constant) and isinstance(value.value, str):
        if value.value == 'bc1dd7622f42a26fa43c8107f0fc8db90d25b77065f680021d75584bc62598c0':
            value.value = '91461b6c4551bc29540cf779dc289411cb41a00ada49cbadfd89e17b5c3649ae'
            changes['packet'] += 1
        elif value.value == '--master-port=29809':
            value.value = '--master-port=29814'
            changes['port'] += 1
assert changes == {'packet': 1, 'port': 1}
exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), __file__, 'exec'), globals())


if __name__ == '__main__':
    unittest.main()
