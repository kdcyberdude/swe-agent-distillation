"""Reuse the frozen integer semantic proof with full-module compiler context; no framework imports."""
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import CodeType,FunctionType,MethodType

H=Path(__file__).resolve().parent
BASE=H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v4.py'
BASE_SHA='437c60de9a030128e739984b4a4c0d7821dea908214c16002d8e42ec73f09185'


def main():
    raw=BASE.read_bytes();assert hashlib.sha256(raw).hexdigest()==BASE_SHA
    spec=importlib.util.spec_from_file_location('_frozen_native_stop_CPUproof4',BASE)
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    scope=dict(vars(base));scope.update(__file__=str(Path(__file__).resolve()),CodeType=CodeType,MethodType=MethodType,BASE=BASE)
    scope.update(WORKER=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v5.py',
        OLD=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v4.py',
        PROOF=H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v5.json',
        PREP=H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v5.json')
    text=ast.get_source_segment(raw.decode(),base.function(raw.decode(),'main'))
    def replace(before,after):
        nonlocal text
        assert text.count(before)==1,(before[:96],text.count(before));text=text.replace(before,after)
    replace("'11bc4982ccaa2f3fccdb857636c533c41c98228dcce10e93a37108a9664bf322'",
        "'c615b98b9bc7ca75151a65a1ab1d2e99af4afdebea86da0ba7acc7077bddad00'")
    first=text.index('    # Whole-worker inverse');last=text.index('    text=SOURCE.read_text()',first)
    text=text[:first]+'''    # Compiler-context binder and the new identity are the only worker changes.
    restored=new.replace(segment(new,'bind_native_stops'),segment(old,'bind_native_stops'))
    restored=restored.replace('BASELINE32K_UNSLOTH_LARGE_SHARDED_V5_ROOT_ALLOWED','BASELINE32K_UNSLOTH_LARGE_SHARDED_V4_ROOT_ALLOWED')
    restored=restored.replace('baseline32k_unsloth_large_GRPO32K_sharded_actual_v5','baseline32k_unsloth_large_GRPO32K_sharded_actual_v4')
    assert restored==old
'''+text[last:]
    replace("    core=ns['_UnslothGRPOTrainer'];original_class_methods={name:getattr(core,name) for name in ('_generate_single_turn','_generate','_generate_and_score_completions')}",'''    core=ns['_UnslothGRPOTrainer']
    names=('_generate_single_turn','_generate','_generate_and_score_completions')
    excerpt_methods={name:getattr(core,name) for name in names}
    def child(code,name):
        found=[item for item in code.co_consts if isinstance(item,CodeType) and item.co_name==name]
        assert len(found)==1;return found[0]
    full_class_code=child(compile(text,str(SOURCE),'exec',dont_inherit=True),'_UnslothGRPOTrainer')
    full_context=[]
    for name,excerpt in excerpt_methods.items():
        code=child(full_class_code,name)
        assert code.co_freevars==excerpt.__code__.co_freevars
        value=FunctionType(code,excerpt.__globals__,excerpt.__name__,excerpt.__defaults__,excerpt.__closure__)
        value.__kwdefaults__=excerpt.__kwdefaults__;value.__annotations__=excerpt.__annotations__.copy()
        setattr(core,name,value)
        full_context.append(dict(method=name,full_code_SHA256=hashlib.sha256(code.co_code).hexdigest(),
            excerpt_code_SHA256=hashlib.sha256(excerpt.__code__.co_code).hexdigest(),
            full_and_excerpt_bytecode_differ=code.co_code!=excerpt.__code__.co_code,
            original_class_cell_retained=value.__closure__ is excerpt.__closure__))
    assert all(row['full_and_excerpt_bytecode_differ'] for row in full_context)
    original_class_methods={name:getattr(core,name) for name in names}''')
    replace('            prompt_ids,ids,logps,extra=obj._generate_single_turn([[],[]])',
        "            assert len(evidence['native_stop_binding_preflight'])==3 and all(row['all_equal'] for row in evidence['native_stop_binding_preflight'])\n            prompt_ids,ids,logps,extra=obj._generate_single_turn([[],[]])")
    replace('        # Execute the actual unchanged wrapper', '''        # Full-source guard still rejects a valid excerpt compiled in a different context.
        compiler_rejections=[]
        for label,code in [('excerpt_context',excerpt_methods['_generate_single_turn'].__code__),
            ('changed_constant',original_class_methods['_generate_single_turn'].__code__.replace(
                co_consts=tuple('mutated_train' if value=='train' else value
                    for value in original_class_methods['_generate_single_turn'].__code__.co_consts)))]:
            original=original_class_methods['_generate_single_turn']
            assert label!='changed_constant' or code.co_consts!=original.__code__.co_consts
            value=FunctionType(code,original.__globals__,original.__name__,original.__defaults__,original.__closure__)
            obj=trainer();obj._generate_single_turn=MethodType(value,obj);evidence={}
            old_config=obj.generation_config;old_kwargs=obj.generation_kwargs
            try:worker.bind_native_stops(obj,evidence)
            except AssertionError as error:
                assert 'full pinned generated source' in str(error)
            else:raise AssertionError(label+' admitted')
            row=evidence['native_stop_binding_preflight'][0]
            assert row['all_equal'] is False and not hasattr(obj,'_native_stop_ids')
            assert obj.generation_config is old_config and obj.generation_kwargs is old_kwargs
            assert obj.eos_token_id==1 and obj.pad_token_id==0
            compiler_rejections.append(dict(case=label,preflight=row,instance_config_unmodified=True))
        good_path=worker.Path
        class ChangedSource:
            def read_bytes(self):return SOURCE.read_bytes()+b'\\n# changed pinned source\\n'
        def wrong_source(value):
            if str(value)==str(SOURCE):return ChangedSource()
            return good_path(value)
        worker.Path=wrong_source;obj=trainer();evidence={}
        try:
            try:worker.bind_native_stops(obj,evidence)
            except AssertionError:pass
            else:raise AssertionError('changed source admitted')
            assert 'native_stop_contract' not in evidence and 'native_stop_binding_preflight' not in evidence
            assert not hasattr(obj,'_native_stop_ids') and obj.generation_config.eos_token_id==1
            compiler_rejections.append(dict(case='changed_source_bytes',rejected_before_compile_or_instance_mutation=True))
        finally:worker.Path=good_path
        # Execute the actual unchanged wrapper''')
    replace("    prior=json.loads((H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v3.json').read_text())",
        "    prior=json.loads((H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v4.json').read_text())")
    replace("schema='baseline32k_unsloth_large_GRPO32K_sharded_CPUproof_v4'",
        "schema='baseline32k_unsloth_large_GRPO32K_sharded_CPUproof_v5'")
    replace('protected_worker3=ref(OLD)','protected_worker4=ref(OLD)')
    replace('exact_worker_inverse_except_native_stop_binding_entered_metadata_version_and_strict_rejection_metadata=True',
        'exact_worker_inverse_except_full_module_compiler_context_binder_and_new_identity=True')
    replace('        negative_contract_cases=rejected,', '''        full_module_compiler_context=full_context,compiler_context_and_integrity_negative_cases=compiler_rejections,
        original_and_candidate_full_module_compile_without_module_execution=True,
        actual_full_context_method_facades_used_for_all_crop_and_mask_cases=True,
        inherited_frozen_semantic_proof_source=ref(BASE),
        negative_contract_cases=rejected,''')
    replace("schema='baseline32k_unsloth_large_GRPO32K_sharded_PREP_v4'",
        "schema='baseline32k_unsloth_large_GRPO32K_sharded_PREP_v5'")
    replace("status='CPU_NATIVE_STOP_PAD_SEMANTICS_PROVED_RUNTIME_HELD'",
        "status='CPU_FULL_MODULE_METHOD_SIGNATURE_AND_STOP_PAD_SEMANTICS_PROVED_RUNTIME_HELD'")
    replace("PREP=ref(H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v3.json')",
        "PREP=ref(H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v4.json')")
    replace("    env=prep['runtime']['environment'];env.pop('BASELINE32K_UNSLOTH_LARGE_SHARDED_V3_ROOT_ALLOWED')\n    env.update(BASELINE32K_UNSLOTH_LARGE_SHARDED_V4_ROOT_ALLOWED='1',HF_HOME='/env/receipts/large-sharded-v4-cache/hf',\n        TRITON_CACHE_DIR='/env/receipts/large-sharded-v4-cache/triton',TORCHINDUCTOR_CACHE_DIR='/env/receipts/large-sharded-v4-cache/inductor')",'''    env=prep['runtime']['environment'];env.pop('BASELINE32K_UNSLOTH_LARGE_SHARDED_V4_ROOT_ALLOWED')
    env.update(BASELINE32K_UNSLOTH_LARGE_SHARDED_V5_ROOT_ALLOWED='1',HF_HOME='/env/receipts/large-sharded-v5-cache/hf',
        TRITON_CACHE_DIR='/env/receipts/large-sharded-v5-cache/triton',TORCHINDUCTOR_CACHE_DIR='/env/receipts/large-sharded-v5-cache/inductor')''')
    start=text.index("    prep['held_runtime_gates'].append(");end=text.index('    sources=dict(',start)
    text=text[:start]+'''    prep['compiler_context_contract']=dict(original_source_SHA256=worker.NATIVE_METHOD_SOURCE_SHA,
        original_and_four_edits_candidate_full_module_compilation=True,module_statements_executed=False,
        recursive_code_extraction_exact_class_and_method=True,
        original_globals_defaults_annotations_and_class_closures_preserved=True,
        original_score_restore_wrapper_code_globals_and_finally_preserved=True,
        unchanged_six_component_signature_gate=True,
        diagnostic_components_before_rejection=['co_code','co_exceptiontable','co_names','co_varnames','co_freevars','co_constants'],
        not_a_GPU_runtime_or_numerical_qualification=True)
    prep['held_runtime_gates'].append('New parent7 changes only identity/worker V5 flag from frozen NVMe parent6. Original nativeSTOP/PAD, packedQAT/math/reward/loss/strictCPUactivation/placement and9009801000 bounds remain. Full-module signature gate, actual generation and genuine updates are future runtime outcomes. No CPU scalar exemption.')
'''+text[end:]
    replace("    for p in [OLD,H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v3.json',H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v3.py',",
        "    for p in [OLD,H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v4.json',BASE,H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v4.json',H/'baseline32k-unsloth-large-parallel-readout-v6.json',")
    exec(compile(text,str(Path(__file__).resolve())+':private-frozen-proof4-main','exec',dont_inherit=True),scope)
    scope['main']()


if __name__=='__main__':main()
