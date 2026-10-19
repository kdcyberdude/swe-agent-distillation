import ast,json,unittest
from pathlib import Path
from cache_export import plan,Progress,BACKEND,disjoint
HERE=Path(__file__).parent;ROOT=HERE.parents[4]
class Tests(unittest.TestCase):
    def setUp(self):self.config=json.loads((ROOT/'models/gemma-4-31b-it-qat-w4a16-ct/config.json').read_text())
    def make(self,p,full=False,cap=2):
        layer=next(i for i,k in enumerate(self.config['text_config']['layer_types']) if (k=='full_attention')==full)
        nk,d=(4,512) if full else (16,256);shape=(2048,nk,32,2*d)
        # Deliberately physically token/head-swapped with padded block stride.
        stride=(32*nk*2*d+128,2*d,nk*2*d,1)
        return plan(self.config,layer,'epoch',list(reversed(range(2048))),shape,stride,p,cap,BACKEND)
    def test_oldest_edge_scatter_and_next_owner_store(self):
        for prompt in (1,1023,1024,1025,2048,26000,32766):
            p=self.make(prompt);ring={slot:t for t,slot in zip(range(p.start,p.stop),p.destination_slots)}
            self.assertEqual(len(ring),min(prompt,1024));self.assertEqual(p.start,max(0,prompt-1024))
            ring[prompt%1024]=prompt
            active=Progress(p,2).before_step(prompt,'epoch')
            self.assertTrue(all(ring[slot]==t for t,slot in active));self.assertEqual(active[0][0],max(0,prompt-1023))
            if prompt>=1024:self.assertEqual(ring[(prompt-1024)%1024],prompt)
    def test_full_history_and_head_mapping(self):
        p=self.make(2049,True);self.assertEqual(p.destination_slots,tuple(range(2049)))
        self.assertEqual(p.NK,4);self.assertEqual(p.D,512)
        for t,physical,offset in zip(range(p.start,p.stop),p.pages,p.offsets):
            self.assertEqual(physical,2047-t//32);self.assertEqual(offset,t%32)
    def test_actual_remaining_context_epoch_and_rewind(self):
        p=self.make(32767,cap=1);state=Progress(p,1)
        with self.assertRaises(ValueError):state.before_step(32767,'epoch')
        p=self.make(26000,cap=3);state=Progress(p,3)
        for bad,epoch in ((25999,'epoch'),(26001,'epoch'),(26000,'wrong')):
            with self.assertRaises(ValueError):state.before_step(bad,epoch)
        state.complete_step(26000,'epoch');state.complete_step(26001,'epoch')
        with self.assertRaises(ValueError):state.before_step(26002,'epoch')
        with self.assertRaises(ValueError):self.make(32767,cap=2)
    def test_unavailable_old_pages_are_not_read(self):
        p=self.make(26000);table=[-1]*2048
        for t,page in zip(range(p.start,p.stop),p.pages):table[t//32]=page
        repl=plan(self.config,p.layer,p.epoch,table,p.source_shape,p.source_stride,p.stop,2,BACKEND)
        self.assertEqual(repl.pages,p.pages)
        table[(p.stop-1)//32]=-1
        with self.assertRaises(ValueError):plan(self.config,p.layer,p.epoch,table,p.source_shape,p.source_stride,p.stop,2,BACKEND)
    def test_backend_head_alias_and_table_guards(self):
        p=self.make(1025)
        for backend,stride in (('unknown',p.source_stride),(BACKEND,(p.source_stride[0],1,p.source_stride[2],1))):
            with self.assertRaises(ValueError):plan(self.config,p.layer,p.epoch,list(range(2048)),p.source_shape,stride,1025,2,backend)
    def test_actual_pointer_interval_alias_guards(self):
        class Storage:
            def __init__(self,ptr,n):self.ptr=ptr;self.n=n
            def data_ptr(self):return self.ptr
            def nbytes(self):return self.n
        class Tensor:
            shape=(2,16,256)
            def __init__(self,ptr,root=None,n=16384):self.ptr=ptr;self.root=ptr if root is None else root;self.n=n
            def untyped_storage(self):return Storage(self.root,self.n)
            def data_ptr(self):return self.ptr
            def element_size(self):return 2
            def storage_offset(self):return (self.ptr-self.root)//2
            def stride(self):return (4096,256,1)
        a=Tensor(4096);b=Tensor(4096+16384)
        disjoint(a,b)
        with self.assertRaisesRegex(ValueError,'overlap'):disjoint(a,Tensor(4096))
        with self.assertRaisesRegex(ValueError,'capacity'):disjoint(Tensor(4096,n=8),b)
    def test_arithmetic_unchanged_except_ring_addresses(self):
        old=(HERE.parent/'attention_v11/gemma31b_attention.cuh').read_text();new=(HERE/'gemma31b_attention.cuh').read_text()
        expected=old.replace('gemma31b_attention_v11','gemma31b_attention_ring_v12').replace('  auto* k=static_cast<type::bfloat16_t*>(keys)+(p*NK+head)*D;','  constexpr int SLOTS=D==256?1024:32768;\n  auto* k=static_cast<type::bfloat16_t*>(keys)+((p%SLOTS)*NK+head)*D;').replace('auto* v=static_cast<type::bfloat16_t*>(values)+(p*NK+head)*D;','auto* v=static_cast<type::bfloat16_t*>(values)+((p%SLOTS)*NK+head)*D;').replace('  int const tid=threadIdx.x,kv=head/(32/NK);','  constexpr int SLOTS=WINDOW?1024:32768;\n  int const tid=threadIdx.x,kv=head/(32/NK);').replace('(t*NK+kv)*D','((t%SLOTS)*NK+kv)*D')
        self.assertEqual(new,expected);ast.parse('class M:\n'+(HERE/'python.inc').read_text())
if __name__=='__main__':unittest.main()
