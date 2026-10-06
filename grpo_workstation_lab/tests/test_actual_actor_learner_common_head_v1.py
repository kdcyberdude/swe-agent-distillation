from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

LAB=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LAB/'adapters'))
import actual_actor_learner_common_head_v1 as candidate
import vllm30_actual_head_row_observer_v1 as observer


class CommonHeadChecks(unittest.TestCase):
    def test_M1_summaries_match_unchanged_original_head_scorer(self):
        torch.manual_seed(17)
        rows=torch.randn(8,13).to(torch.bfloat16)
        weight=torch.randn(37,13).to(torch.bfloat16)
        targets=torch.arange(8,dtype=torch.long)
        head=lambda values:F.linear(values,weight)
        reference=candidate.frozen.head_details(rows,targets,head,1,30.)
        for index in range(8):
            result=candidate.row_details(rows[index:index+1],int(targets[index]),head)
            self.assertEqual(result['raw_target_logit'],reference['raw_target_logits'][index])
            self.assertEqual(result['softcapped_target_logit'],reference['softcapped_target_logits'][index])
            self.assertEqual(result['FP32_logsumexp'],reference['full_vocabulary_logsumexp'][index])
            self.assertEqual(result['selected_raw_logprob'],reference['selected_scores'][index])
        self.assertFalse(torch.cuda.is_initialized())

    def test_selected_service_envelope_agreement_and_fault(self):
        selected={'main_pid':17,'main_start_ticks':123,'invocation_id':'inv','control_group':'/unit'}
        live={'observed_live':True,'main_pid':17,'main_start_ticks':123,'invocation_id':'inv','cgroup':'/unit'}
        self.assertIs(candidate.binding.selected({'selected':selected,'observed_live':live}),selected)
        live['invocation_id']='foreign'
        with self.assertRaises(ValueError):candidate.binding.selected({'selected':selected,'observed_live':live})

    def test_first_targets_exact_saved_learner_indices_and_frozen_prefix(self):
        import json
        config=json.loads((LAB/'reports/actual_actor_fresh93_head_row_observer_config_template_v1.json').read_text())
        evidence=json.loads((LAB/'experiments/MATCHEDCASTFIRSTCALLCPU1/first_call_evidence_v1.json').read_text())
        saved=torch.load(LAB/'experiments/MATCHEDCASTFIRSTCALLWORLD3V1/rank_0_worst_head_rows.pt',map_location='cpu',weights_only=True)
        for target in config['targets']:
            index=target['reference']['action_index'];offset=saved['action_indices'].index(index)
            self.assertEqual(int(saved['target_ids'][offset]),target['target_token_id'])
            prefix=evidence['case']['prompt']+evidence['case']['generated'][:index]
            self.assertEqual(observer.ids_sha(prefix),target['prefix_ids_sha256'])
            self.assertEqual(len(prefix)-1,target['query_position'])
        self.assertFalse(torch.cuda.is_initialized())


if __name__=='__main__':unittest.main()
