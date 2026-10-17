import json,unittest
from pathlib import Path
from graph import Headers,MODEL,main_graph,mtp_graph
from state_transition import verification
class QwenOriginalGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=json.loads((MODEL/'config.json').read_text());cls.h=Headers();cls.g=main_graph(cls.c,cls.h,5);cls.m=mtp_graph(cls.c,cls.h)
    def test_exact48GDN16full_and_native_gate_types(self):
        ops=[n['op'] for n in self.g.nodes]
        self.assertEqual(ops.count('original_FP32_GDN_gated_RMS_SiLU'),48);self.assertEqual(ops.count('native_full_causal_attention'),16)
        for n in self.g.nodes:
            if n['op']=='original_FP32_GDN_gated_RMS_SiLU':self.assertEqual(n['attrs']['norm_weight_offset'],0);self.assertTrue(n['attrs']['FP32_state'])
            if n['op']=='native_BF16_sigmoid_gate_mul':self.assertEqual(n['attrs']['activation'],'sigmoid_notSiLU')
    def test_original_FP8_headers_and_native_BF16_exemptions(self):
        for n in self.g.nodes+self.m.nodes:
            if n['op']=='original_FP8_projection':
                for c in n['attrs']['components']:self.assertEqual(c['weight']['dtype'],'F8_E4M3');self.assertEqual(c['original_scale']['dtype'],'BF16')
        fc=next(n for n in self.m.nodes if n['outputs']==['mtp.fc']);self.assertEqual(fc['op'],'original_BF16_projection');self.assertEqual(fc['attrs']['K'],10240)
        for n in self.g.nodes:
            if n['outputs'][0].endswith('.linear_attn.ba'):self.assertEqual(n['op'],'original_BF16_projection');self.assertTrue(n['attrs']['components'][0]['prefix'].endswith('in_proj_b'))
    def test_gemma_weight_plus1_fused_residual_not_split(self):
        fused=[n for n in self.g.nodes if n['op']=='native_fused_add_GemmaRMS'];self.assertGreater(len(fused),64)
        self.assertTrue(all(n['attrs']['weight_offset']==1 and n['attrs']['preserve_FP32_add_statistics_and_original_BF16_residual_cast'] for n in fused))
    def test_dependency_order_and_no_fake_execution(self):
        outputs={v for n in self.g.nodes for v in n['outputs']};seen=set()
        for n in self.g.nodes:
            for i in n['inputs']:
                if i in outputs:self.assertIn(i,seen)
            seen.update(n['outputs'])
        with self.assertRaises(NotImplementedError):self.g.execute()
    def test_trained_layer_reused_four_and_native_acceptance_columns(self):
        for accepted in range(5):
            t=verification(accepted,anchor_position=25000);self.assertEqual(t['trained_layer_indices'],[0,0,0,0]);self.assertEqual(t['native_accepted_count'],accepted+1)
            self.assertEqual(t['recurrent_temporal_column'],accepted);self.assertEqual(t['conv_tail_width'],7-accepted);self.assertEqual(len(t['consumed_positions']),accepted+1)
            self.assertEqual(t['correction_or_bonus_emitted_but_unconsumed_position'],25001+accepted)
        with self.assertRaises(ValueError):verification(4,anchor_position=32763)
        with self.assertRaises(ValueError):verification(1,anchor_position=25000,query_tokens=3)
    def test_native_MTP_embedding_then_hidden_and_full_attention_only(self):
        concat=next(n for n in self.m.nodes if n['op']=='concat_embedding_THEN_hidden');self.assertEqual(concat['inputs'],['mtp.embedding_norm','mtp.hidden_norm'])
        self.assertEqual(sum(n['op']=='native_full_causal_attention' for n in self.m.nodes),1)
        self.assertFalse(any(n['op']=='original_FP32_GDN_gated_RMS_SiLU' for n in self.m.nodes))
if __name__=='__main__':unittest.main()
