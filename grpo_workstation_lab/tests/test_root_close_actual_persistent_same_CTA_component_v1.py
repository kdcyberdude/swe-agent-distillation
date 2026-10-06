"""Reuse only the two saved-header/read-free closure checks under the new preset."""
from pathlib import Path
import sys
from types import FunctionType
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'tests')]
import root_close_actual_persistent_same_CTA_component_v1 as c
import test_root_close_actual_persistent_grid4_component_v1 as previous


class CPU(previous.CPU):
    pass


for name in ('test_actual_new_config_and_dynamic_saved_owner_only', 'test_original_close_code_and_read_free_default'):
    old = getattr(previous.CPU, name)
    setattr(CPU, name, FunctionType(old.__code__, {**old.__globals__, 'c': c}, argdefs=old.__defaults__))

if __name__ == '__main__': unittest.main()
