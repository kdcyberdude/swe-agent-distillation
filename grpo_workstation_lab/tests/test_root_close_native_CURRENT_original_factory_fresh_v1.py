"""Fresh terminal result identity negatives; no runtime/lease or payload reads."""
import copy
from pathlib import Path
import sys
import unittest
LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'orchestration'))
import root_close_native_CURRENT_original_factory_fresh_v1 as helper

class CPU(unittest.TestCase):
    def fixture(self):
        source={'actual_fixture':'0'*64};owner={'invocation_id':'1'*32}
        metadata={'adapter_sha256':'2'*64,'applied_prepared_sha256':['3'*64]}
        manifest={'source_sha256':source}
        row={'status':'restore_only_full_genuine_segment_complete','rank':0,'manifest_sha256':'4'*64,
            'invocation_id':owner['invocation_id'],'source_sha256':source,'optimizer_steps':0,'optimizer_admission':False,
            'updates_completed_unchanged':5,'adapter_sha256':metadata['adapter_sha256'],
            'consumed_prepared_sha256':metadata['applied_prepared_sha256'][-1],'CPU_CUDA_RNG_exact':True,
            'exported_vs_restored_scores_exact':True,'frozen_base_sentinels_unchanged':True,
            'custom_forward_native_actor_parity_claim':False,'input_tokens':1597,'sampled_actions':295,
            'sampled_action_scores':[-.1]*295,'evaluation_source':{'full_segment':True,'prepared_rollout_index':0,'segment_index':0},
            'optimizer_state':{'tensor_count':660,'optimizer_step_values':[5.]*220},'selected_negative_log_likelihood':.1,'elapsed_seconds':600.}
        started={key:row[key] for key in ('rank','manifest_sha256','invocation_id','source_sha256','optimizer_steps','optimizer_admission','evaluation_source')}
        return row,started,manifest,owner,metadata
    def test_complete_original_full_call_identity(self):
        row,started,manifest,owner,metadata=self.fixture()
        helper.validate_rank(0,row,started,manifest,owner,metadata,'4'*64)
    def test_stale_owner_short_call_step_and_failed_state_refused(self):
        for key,value in (('invocation_id','5'*32),('input_tokens',32),('sampled_actions',32),('optimizer_steps',1),
                ('CPU_CUDA_RNG_exact',False),('exported_vs_restored_scores_exact',False),('frozen_base_sentinels_unchanged',False)):
            row,started,manifest,owner,metadata=self.fixture();row[key]=value
            with self.subTest(key=key),self.assertRaises(RuntimeError):helper.validate_rank(0,row,started,manifest,owner,metadata,'4'*64)
    def test_wrong_namespace_before_live_import(self):
        with self.assertRaisesRegex(RuntimeError,'namespace'):helper.close(LAB/'experiments/RESUMNATIVEK6UPDATECURRENTBASE1')

if __name__=='__main__':unittest.main()
