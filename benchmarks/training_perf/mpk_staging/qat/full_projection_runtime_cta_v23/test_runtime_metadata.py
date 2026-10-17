"""Source/ABI fixtures only, no host/device compiler or numerical tensors."""
import ast,importlib.util,re,struct,sys,tempfile,unittest
from pathlib import Path
from metadata import word,fields,expected_bindings,pack_host_variant,unpack_host_variant
from make_patch import BASE,build
p=Path(__file__).parent.parent/'full_projection_integration_v11/plan.py';sp=importlib.util.spec_from_file_location('qat_native_plan_v23',p);plan=importlib.util.module_from_spec(sp);sp.loader.exec_module(plan)
def expressions(source):
    start=source.index('int TaskRegister::register_gemma31b_native_CTA_task(');end=source.index('int TaskRegister::register_gemma31b_native_BF16_epilogue_task(',start);s=source[start:end];out=[];cursor=0
    while True:
        begin=s.find('code.e(',cursor)
        if begin<0:return out
        i=begin+len('code.e(');first=i;depth=1;quoted=False;escaped=False
        while depth:
            c=s[i]
            if quoted:
                if escaped:escaped=False
                elif c=='\\':escaped=True
                elif c=='"':quoted=False
            elif c=='"':quoted=True
            elif c=='(':depth+=1
            elif c==')':depth-=1
            i+=1
        out.append(s[first:i-1]);cursor=i
class IntegerDivision(ast.NodeTransformer):
    def visit_BinOp(self,node):
        self.generic_visit(node)
        if isinstance(node.op,ast.Div):node.op=ast.FloorDiv()
        return node
def render(source,params):
    n,k,_,_,_,tn,tk,outputs=params;ns=dict(n=n,k=k,p=params,tn=tn,tk=tk,outputs=outputs,str=str)
    def value(expr,extra=None):
        tree=IntegerDivision().visit(ast.parse(expr.replace('std::to_string','str'),mode='eval'));ast.fix_missing_locations(tree)
        return eval(compile(tree,'actual_code_e_expression','eval'),{'__builtins__':{}},ns|dict(extra or {}))
    e=expressions(source)
    if len(e)!=5:raise ValueError('Actual nativeCTA emitter source shape changed')
    return value(e[0])+''.join(value(e[1],{'i':i}) for i in range(outputs))+''.join(value(x) for x in e[2:])
class RuntimeMetadata(unittest.TestCase):
    def test_exact64bit_union_and_poison_boundary_rejection(self):
        for cta in range(170):
            x=fields(word(cta,170),170);self.assertEqual(x,dict(task_offset=cta,request_id=cta,kv_idx=0,merge_task_offset=0));self.assertEqual(struct.unpack('<Q',word(cta,170))[0],cta)
        for cta in (-1,170,2**31):
            with self.assertRaises(ValueError):word(cta,170)
        for raw in (b'\xff'*8,struct.pack('<iI',0,1)):
            with self.assertRaises(ValueError):fields(raw,170)
    def test_actual_emitter168_variants_become_one_without_arithmetic_edits(self):
        p=plan.prepare(5376,21504,170,101376,symbolic=True)
        with tempfile.TemporaryDirectory() as d:
            patch=build(BASE,Path(d)/'runtime.patch');old=(BASE/'src/kernel/task_register.cc').read_text();new=patch['changes']['src/kernel/task_register.cc'];before=set();after=set()
            for t in p['tasks']:
                params=[5376,21504,170,101376,t['virtual_CTA'],64,128,len(t['chunks'])];before.add(render(old,params));after.add(render(new,params))
            self.assertEqual(len(before),168);self.assertEqual(len(after),1);self.assertIn('task_desc->task_metadata.task_offset',next(iter(after)))
            self.assertEqual(next(iter(after)).count('task_desc->task_metadata.task_offset'),1)
            # Entire native device pipeline, ordered reduction and epilogue
            # headers are untouched by this source patch.
            self.assertEqual(set(patch['changes']),{'src/kernel/graph.cc','src/kernel/runtime.cc','src/kernel/task_register.cc'})
    def test_observedSM89shape_native256_rejects_unchanged_worker128(self):
        cfg=plan.native.native.configuration(5376,21504,128)
        self.assertEqual((cfg['thread_N'],cfg['thread_K'],cfg['threads']),(128,128,256))
        with self.assertRaises(NotImplementedError):plan.prepare(5376,21504,128,101376,symbolic=True)
        worker=(BASE/'include/mirage/persistent_kernel/persistent_kernel.cuh').read_text();self.assertIn('#define WORKER_NUM_THREADS 128',worker)
    def test_tagged_host_variant_uses_existing_slot_and_validates_before_FullTaskDesc(self):
        for cta in range(512):
            for variant in (0,1,65535):
                self.assertEqual(unpack_host_variant(pack_host_variant(cta,variant),65536),(cta,variant))
        for invalid in (0,-1,0x20000000,0x60000000,2**31):
            with self.assertRaises(ValueError):unpack_host_variant(invalid,1)
        with self.assertRaises(ValueError):unpack_host_variant(pack_host_variant(0,1),1)
        with tempfile.TemporaryDirectory() as d:
            x=build(BASE,Path(d)/'runtime.patch')['changes'];g=x['src/kernel/graph.cc'];pos=g.index('int packed_native_variant=');self.assertGreater(pos,g.rfind('register_gemma31b_native_CTA_task(',0,pos))
            runtime=x['src/kernel/runtime.cc'];begin=runtime.index('int native_CTA=-1;');decode=runtime.index('variant_id=static_cast<int>(packed&0xffffu);',begin);construct=runtime.index('FullTaskDesc task(task_type, variant_id);',begin)
            self.assertLess(decode,construct);self.assertIn('Missing tagged original native CTA host metadata',runtime)
            self.assertNotIn('include/mirage/kernel/graph.h',x)
    def test_retained_actual_graph_metadata_fixture_and_mismatch_rejection(self):
        import copy,json
        from audit import audit
        artifact=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_qat_fullK_codegen_v11/qat_fullK_task_graph.json')
        graph=json.loads(artifact.read_text());p=plan.prepare(5376,21504,170,101376,symbolic=True)
        by_rows={tuple(t['output_rows']):t['virtual_CTA'] for t in p['tasks']};cap=p['partials']['shape'][1]
        for task in graph['all_tasks']:
            if task['task_type']!=133:continue
            cta=by_rows[tuple(o['offset']//(cap*4) for o in task['outputs'])];task.update(fields(word(cta,170),170));task['expert_offset']=cta;task['variant_id']=0
        self.assertTrue(audit(graph,p)['verified_runtime_CTA_metadata'])
        bad=copy.deepcopy(graph);t=next(t for t in bad['all_tasks'] if t['task_type']==133);t['request_id']+=1
        with self.assertRaises(ValueError):audit(bad,p)
        bad=copy.deepcopy(graph);t=next(t for t in bad['all_tasks'] if t['task_type']==133);t['outputs'][0]['offset']+=cap*4
        with self.assertRaises(ValueError):audit(bad,p)
if __name__=='__main__':unittest.main()
