"""Preserved original worker epoch and rank mapping checks."""
from pathlib import Path
import sys
import unittest
LAB=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(LAB/'orchestration'),str(LAB/'tests')]
import root_close_native_CURRENT_original_factory_fresh_v2 as helper
from test_root_close_native_CURRENT_original_factory_fresh_v1 import CPU as Previous

class CPU(unittest.TestCase):
    def fixture(self):
        row,started,manifest,owner,metadata=Previous().fixture()
        row.update(worker_pid=123,worker_start_ticks=456,cuda_local_rank=0,uuid='GPU_fixture')
        started.update({key:row[key] for key in ('worker_pid','worker_start_ticks','cuda_local_rank','uuid')})
        manifest['resource_request']={'gpu_uuids':['GPU_fixture']*6}
        helper._epochs.clear()
        return row,started,manifest,owner,metadata
    def test_started_epoch_and_GPU_mapping_before_live_queries(self):
        for key,value in (('worker_pid',124),('worker_start_ticks',457),('cuda_local_rank',1),('uuid','wrongGPU')):
            row,started,manifest,owner,metadata=self.fixture();row[key]=value
            with self.subTest(key=key),self.assertRaisesRegex(RuntimeError,'physical GPU'):helper.validate_rank(0,row,started,manifest,owner,metadata,'4'*64)
    def test_duplicate_workers_refused(self):
        row,started,manifest,owner,metadata=self.fixture()
        helper.validate_rank(0,row,started,manifest,owner,metadata,'4'*64)
        with self.assertRaisesRegex(RuntimeError,'distinct'):helper.validate_rank(0,row,started,manifest,owner,metadata,'4'*64)
    def test_natural_close_code_and_main_rebound_to_V2(self):
        self.assertIs(helper._original_close.__code__,helper._fresh_closure_source_v2.close.__code__)
        self.assertIs(helper._original_close.__globals__,vars(helper));self.assertIs(helper.main.__globals__,vars(helper))

if __name__=='__main__':unittest.main()
