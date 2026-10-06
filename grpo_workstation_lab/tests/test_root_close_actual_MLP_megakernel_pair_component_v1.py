"""CPU source/saved-output fixtures only; never execute a closure or read GPUs."""
import copy
import json
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(LAB/'orchestration'),str(LAB/'tests')]
import root_close_actual_MLP_megakernel_pair_component_v1 as h
import test_root_close_actual_MLP_paired_FW_component_v1 as _fixtures

PROOF={name:{'path':'synthetic_'+name,'sha256':'a'*64} for name in ('terminal','lease_close','result')}
REUSED_VIEW=SimpleNamespace(**{**vars(h),'previous':h.previous.previous})


class CPU(unittest.TestCase):
    def setUp(self):
        self.guard=patch.object(h,'actual_shape_proof',return_value=PROOF);self.guard.start()

    def tearDown(self): self.guard.stop()

    def facts(self,passed=True):
        manifest,owner,started,report=_fixtures.ClosureChecks().facts(passed)
        actual=json.loads((LAB/'configs/actual_MLP_megakernel_pair_BCB_component_v1.json').read_text())
        manifest=actual
        for row in (started,report):
            row['contract']=actual['component_contract'];row['source_sha256']=actual['source_sha256']
        for name,run in report['runs'].items():
            count=9 if name=='candidate' else 0
            run['timing'].update(actual_megakernel={'calls':count,'persistent_compute_launches':count,
                'rows':[1024]*8+[575] if count else [],'compiled_shared_bytes':[24576]*count,
                'call_API_seconds':[.01]*count},actual_same_CTA_qualification=PROOF,
                compile_first_launch_and_counter_overheads_inside_measured_backward=True)
        return manifest,owner,started,report

    def test_packet_config_actual_dynamic_owner_and_changed_epoch(self):
        old=_fixtures.ClosureChecks.test_actual_packet_config_dynamic_owner_and_wrong_epoch
        code=old.__code__.replace(co_consts=tuple(value.replace('actual_MLP_paired_FW_BCB_component_v1',
            'actual_MLP_megakernel_pair_BCB_component_v1') if isinstance(value,str) else value for value in old.__code__.co_consts))
        FunctionType(code,{**old.__globals__,'h':REUSED_VIEW})(self)

    def test_strict_pass_byte_failure_and_runtime_failure(self):
        old=_fixtures.ClosureChecks.test_strict_pass_and_byte_failure_preserve_status
        FunctionType(old.__code__,{**old.__globals__,'h':REUSED_VIEW})(self)

    def test_changed_actual_launches_rows_source_proof_or_clear_refused(self):
        mutations=(lambda row:row['runs']['candidate']['timing']['actual_megakernel'].update(calls=8),
            lambda row:row['runs']['baseline_after']['timing']['actual_megakernel'].update(persistent_compute_launches=1),
            lambda row:row['runs']['candidate']['timing']['actual_megakernel'].update(rows=[1024]*9),
            lambda row:row['runs']['candidate']['timing']['actual_megakernel'].update(compiled_shared_bytes=[100*1024]*9),
            lambda row:row['runs']['candidate']['timing'].update(actual_same_CTA_qualification={}),
            lambda row:row['runs']['candidate'].update(cache_empty_after_clear=False),
            lambda row:row.update(optimizer_steps=1))
        for mutate in mutations:
            manifest,owner,started,report=self.facts();mutate(report)
            with self.assertRaises(RuntimeError):
                h.classify('mlp',{'Result':'success','ExecMainStatus':'0'},started,report,manifest,owner,'f'*64)

    def test_unchanged_natural_terminal_exact_single_lease_and_default_dry(self):
        old=_fixtures.ClosureChecks.test_unchanged_natural_terminal_and_exact_single_lease
        FunctionType(old.__code__,{**old.__globals__,'h':REUSED_VIEW})(self)
        self.assertIs(h.close.__globals__['classify'],h.classify)
        self.assertIs(h.close.__globals__['immutable_inputs'],h.immutable_inputs)
        self.assertEqual(h.close.__code__,h.previous.previous.close.__code__)


if __name__=='__main__':unittest.main()
