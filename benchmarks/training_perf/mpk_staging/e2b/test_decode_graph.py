import importlib.util
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
spec = importlib.util.spec_from_file_location('e2b_graph', HERE/'decode_graph.py')
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)


class GraphContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT/'models/gemma-4-E2B-it/config.json').read_text())
        cls.g = m.graph(cls.config)
        cls.by = {t.output: t for t in cls.g.tasks}

    def test_real_checkpoint(self):
        c = self.config['text_config']
        self.assertEqual((c['hidden_size'], c['num_hidden_layers'], c['hidden_size_per_layer_input']), (1536,35,256))
        self.assertEqual(len([t for t in self.g.tasks if t.op=='gemma_attention']),35)
        self.assertEqual(len([t for t in self.g.tasks if t.op=='kv_store']),15)

    def test_shared_owner_no_duplicate_writes(self):
        for i in range(15,35):
            a = self.by[f'layers.{i}.attention']
            self.assertTrue(a.attrs['read_only'])
            self.assertEqual(a.attrs['kv_owner'],14 if i%5==4 else 13)
            self.assertNotIn(f'layers.{i}.cache_write',self.by)
            self.assertEqual(self.by[f'layers.{i}.gate_up'].shape,(1,24576))
        self.assertEqual(self.by['layers.14.gate_up'].shape,(1,12288))

    def test_attention_and_rope(self):
        for i in range(35):
            a = self.by[f'layers.{i}.attention']
            r = self.by[f'layers.{i}.q_rope']
            full = i%5==4
            self.assertEqual(a.attrs['scale'],1.0)
            self.assertEqual(a.attrs['window'],0 if full else 512)
            self.assertEqual(r.attrs['head_dim'],512 if full else 256)
            self.assertEqual(r.attrs['rotary_fraction'],.25 if full else 1.0)
            self.assertEqual(r.attrs['proportional'],full)

    def test_bf16_boundaries_and_ple(self):
        self.assertEqual(self.by['ple_norm'].attrs['normalized_width'],256)
        self.assertEqual([self.by[n].op for n in ['logits_div','logits_tanh','logits_softcap']],['div_scalar','tanh','mul_scalar'])
        self.assertFalse(any(t.op=='gemma_rmsnorm_plus_one' for t in self.g.tasks))
        for i in range(35):
            self.assertIn(f'layers.{i}.scaled',self.by)
            self.assertEqual(self.by[f'layers.{i}.ple_input'].attrs['offset'],i*256)

    def test_complete_backend_before_emission(self):
        class Backend:
            operations = {'bf16_linear'}
            def emit(self, task):
                raise AssertionError('partial mutation before missing capability check')
        with self.assertRaisesRegex(NotImplementedError,'gemma_attention'):
            self.g.emit(Backend())

    def test_progress_context_and_stop(self):
        p=m.DecodeProgress(26000,100)
        self.assertEqual(p.next_position,25999)
        p.accept(3)
        self.assertEqual(p.next_position,26000)
        p.accept(106)
        self.assertTrue(p.finished)
        with self.assertRaises(RuntimeError):p.accept(7)
        with self.assertRaises(ValueError):m.DecodeProgress(32700,100)

    def test_source_bound_to_retained_native(self):
        sources=m.bind_sources(ROOT)
        model=[h for p,h in sources.items() if p.endswith('/models/gemma4.py')][0]
        self.assertEqual(model,'16ac0a67dcf5dd695a59edb177f20e1e69d9c3ec45c5883744470c7c06c516a3')


if __name__=='__main__':unittest.main()
