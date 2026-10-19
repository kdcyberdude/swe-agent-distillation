import json,unittest
from collections import Counter
from graph import CONFIG,graph,read_header
from cache_contract import interval
class Original31BGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.config=json.loads(CONFIG.read_text());cls.header,_=read_header();cls.g=graph(cls.config,cls.header);cls.nodes={n.name:n for n in cls.g.nodes}
    def test_actual60owners_noPLE_or_sharedKV(self):
        stores=[n for n in self.g.nodes if n.op=='native_multihead_kv_store'];attention=[n for n in self.g.nodes if n.op=='native_multihead_attention']
        self.assertEqual(len(stores),60);self.assertEqual(len(attention),60)
        self.assertEqual(Counter(n.attrs['window'] for n in attention),{1024:50,0:10})
        self.assertFalse(any('ple' in n.name for n in self.g.nodes))
        for i in range(60):self.assertEqual(self.nodes[f'layers.{i}.attention'].inputs[1],f'layers.{i}.cache_write')
    def test_exact31B_full_and_sliding_geometry_notE2B(self):
        for i,NK,D,N in [(0,16,256,16384),(5,4,512,20480)]:
            a=self.nodes[f'layers.{i}.attention'];q=self.nodes[f'layers.{i}.qkv']
            self.assertEqual((a.attrs['NQ'],a.attrs['NK'],a.attrs['D']),(32,NK,D));self.assertEqual(q.shape,(1,N))
            self.assertEqual(q.attrs['K'],5376)
    def test_full_only_original_Kduplicates_V_before_different_transforms(self):
        full=self.nodes['layers.5.qkv'].attrs['components'];sliding=self.nodes['layers.0.qkv'].attrs['components']
        self.assertEqual(full[1],full[2]);self.assertNotEqual(sliding[1]['checkpoint_prefix'],sliding[2]['checkpoint_prefix'])
        self.assertIn('layers.5.k_rope',self.nodes);self.assertNotIn('layers.5.v_rope',self.nodes)
        self.assertEqual(len(self.nodes['layers.5.v_norm'].inputs),1);self.assertEqual(len(self.nodes['layers.5.k_norm'].inputs),2)
    def test_every_projection_original_group32_header_and_missing_fullK(self):
        q=[n for n in self.g.nodes if n.op=='original_qat_projection'];self.assertEqual(len(q),60*4)
        for n in q:
            self.assertIn(n.attrs['K'],(5376,8192,16384,21504));self.assertIn('missing',n.attrs['lowering'])
            for r in n.attrs['components']:
                self.assertEqual(r['packed']['dtype'],'I32');self.assertEqual(r['scales']['dtype'],'BF16')
                self.assertEqual(r['scales']['shape'][1],n.attrs['K']//32)
    def test_dynamic32K_cache_progression(self):
        self.assertEqual(interval(self.config,0,32767)['start'],32768-1024)
        self.assertEqual(interval(self.config,5,32767)['start'],0)
        self.assertEqual(interval(self.config,0,0)['stop'],1)
        for position in (1023,1024,20000,26000):
            cache=interval(self.config,0,position)
            self.assertEqual(cache['stop'],position+1)
            self.assertLessEqual(cache['stop']-cache['start'],1024)
        with self.assertRaises(ValueError):interval(self.config,0,32768)
    def test_dependencies_and_native_softcap_cast_boundaries(self):
        seen=set()
        for n in self.g.nodes:
            for name in n.inputs:
                if name in self.nodes:self.assertIn(name,seen)
            seen.add(n.name)
        self.assertEqual([n.op for n in self.g.nodes[-3:]],['bf16_div30','bf16_tanh','bf16_mul30'])
        self.assertFalse(self.nodes['logits'].attrs['quantized'])
        with self.assertRaises(NotImplementedError):self.g.execute()
if __name__=='__main__':unittest.main()
