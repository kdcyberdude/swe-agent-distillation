"""Actual originalconfig/header/source metadata tests, no payload/device import."""
import copy,unittest
import plan
class ExactPlan(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.p=plan.build();cls.config=__import__('json').loads(plan.CONFIG.read_text())['text_config'];cls.nodes={n['name']:n for n in cls.p['nodes']}
 def test_original_header_bindings(self):
  self.assertEqual(len(self.p['bindings']),1652);self.assertEqual(self.p['original_physical_QAT_matrices'],410);self.assertEqual(self.p['logical_fused_QAT_projections'],240)
  for key,r in self.p['bindings'].items():
   want='I32' if key.endswith('weight_packed') else 'I64' if key.endswith('weight_shape') else 'BF16'
   self.assertEqual(r['dtype'],want);self.assertFalse(r['payload_loaded']);self.assertEqual(r['bytes'],r['data_offsets'][1]-r['data_offsets'][0])
 def test_heads_cache_owner_and_geometry(self):
  self.assertEqual(sum(c['kind']=='sliding_attention' for c in self.p['caches']),50);self.assertEqual(sum(c['kind']=='full_attention' for c in self.p['caches']),10)
  for c in self.p['caches']:
   self.assertEqual(c['layer'],self.p['caches'].index(c));self.assertFalse(c['shared_with_other_layers']);a=self.nodes[f'layers.{c["layer"]}.attention']['attrs'];self.assertEqual(a['NQ'],32);self.assertEqual(a['NK'],c['NK']);self.assertEqual(a['GQA'],32//c['NK']);self.assertEqual(a['D'],c['D']);self.assertEqual(a['scale'],1.)
 def test_positions_ring_and_full_edges(self):
  for p in (0,1023,1024,1025,20000,26000,32767):
   sliding=plan.interval(0,p,self.config);full=plan.interval(5,p,self.config);self.assertEqual(sliding['store_slot'],p%1024);self.assertEqual(sliding['start'],max(0,p-1023));self.assertEqual(full['store_slot'],p);self.assertEqual(full['start'],0)
  for p in (-1,32768,True):
   with self.assertRaises(ValueError):plan.interval(0,p,self.config)
 def test_norm_residual_scalar_and_RoPE(self):
  self.assertEqual(sum(n['attrs'].get('device_rows',0) for n in self.p['nodes'] if n['op']=='rmsnorm_bf16'),3841)
  for i in range(60):
   pre=f'layers.{i}';self.assertEqual(self.nodes[pre+'.attn_residual']['inputs'][1],'hidden' if i==0 else f'layers.{i-1}.scaled');self.assertEqual(self.nodes[pre+'.ff_residual']['inputs'][1],pre+'.attn_residual');self.assertEqual(self.nodes[pre+'.scaled']['attrs']['scalar_dtype'],'BF16')
   for q in ('q','k'):
    r=self.nodes[pre+'.'+q+'_rope']['attrs'];self.assertTrue(r['is_neox_style']);self.assertEqual(r['active_rotary_pairs'],64 if i%6==5 else 128)
  self.assertTrue(self.nodes['final_norm']['attrs']['BF16_norm_before_weight']);self.assertEqual(self.nodes['final_norm']['attrs']['weight_offset'],0)
 def test_native_fusion_order_and_original_K_equals_V(self):
  for f in self.p['native_fused_bindings']:
   if f['name'].endswith('.qkv'):
    names=[r['original_prefix'].rsplit('.',1)[1] for r in f['components_in_native_order']];self.assertEqual(names[:2],['q_proj','k_proj']);self.assertEqual(names[2],'k_proj' if int(f['name'].split('.')[1])%6==5 else 'v_proj')
   if f['name'].endswith('.gate_up'):self.assertEqual([r['original_prefix'].rsplit('.',1)[1] for r in f['components_in_native_order']],['gate_proj','up_proj'])
   self.assertFalse(f['runtime_binding_observed']);self.assertEqual(f['original_fused_B']['dtype'],'I32');self.assertEqual(f['original_permuted_scales']['dtype'],'BF16')
 def test_binding_dependencies_and_head_alias(self):
  known={'token','position','normalizer','rope.sliding_attention','rope.full_attention'}|set(self.p['bindings'])
  for c in self.p['caches']:known|={f'cache.{c["layer"]}.K',f'cache.{c["layer"]}.V'}
  for f in self.p['native_fused_bindings']:known|={f'native.{f["name"]}.B',f'native.{f["name"]}.scales'}
  for n in self.p['nodes']:
   self.assertTrue(set(n['inputs'])<=known,(n['name'],set(n['inputs'])-known));known.add(n['name'])
  self.assertEqual(self.nodes['embedding']['inputs'][1],self.nodes['logits']['inputs'][1]);self.assertTrue(self.nodes['logits']['attrs']['tied_original_storage'])
 def test_memory_and_explicit_backend_rejections(self):
  m=self.p['memory'];self.assertEqual(m['BF16_ring_KV_bytes'],3523215360);self.assertEqual(m['runtime_text_weight_bytes_no_original_staging_copy'],19356951160)
  g=self.p['specific_runtime_gaps'];self.assertEqual(g['sms128_native256_projections'],240);self.assertEqual(g['sms170_native256_projections'],120);self.assertEqual(g['Task133_current_K_guard_rejects'],60);self.assertEqual(g['sms128_wholeCTA_exports_exceed_TaskDesc3'],60)
if __name__=='__main__':unittest.main()
