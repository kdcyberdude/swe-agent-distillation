"""One-use, CPU-only source repair proof for the retained text processor failure."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPORT = ROOT / 'results/training_perf/baseline32k-unsloth-functional-source-export-v1'
RECEIPT = ROOT / 'results/training_perf/gpu_queue/jobs/baseline32k-unsloth-GRPO-functional-v1/worker/functional-controller.json'
WORKER = HERE / 'baseline32k-unsloth-GRPO-functional-v2.py'
PROOF = HERE / 'baseline32k-unsloth-GRPO-functional-CPUproof-v2.json'
PREP = HERE / 'baseline32k-unsloth-GRPO-functional-PREP-v2.json'

ADAPTER = '''def bind_text_processor(processor, prepare, audit):
    """Normalize only text-only tokenized conversations on this processor instance."""
    original=processor.apply_chat_template
    status=dict(scope='Per-instance text-only tokenize=True compatibility; original dataset and template unchanged.',
        processor_class=processor.__class__.__module__+'.'+processor.__class__.__qualname__,
        normalizer=prepare.__module__+'.'+prepare.__qualname__,normalized_calls=0,normalized_messages=0)
    audit['text_processor_compatibility']=status
    def wrapped(conversation,*args,**kwargs):
        if kwargs.get('tokenize') is not True:return original(conversation,*args,**kwargs)
        assert not args and isinstance(conversation,(list,tuple)) and conversation
        batched=isinstance(conversation[0],(list,tuple))
        batches=conversation if batched else [conversation]
        for messages in batches:
            assert isinstance(messages,(list,tuple)) and messages
            for message in messages:
                assert isinstance(message,dict) and message.get('role') in ('user','system','assistant')
                content=message.get('content')
                assert not (message['role']=='system' and isinstance(content,str)), 'String system content has a different structured-template whitespace contract.'
                assert isinstance(content,str) or (isinstance(content,list) and all(
                    isinstance(block,dict) and block.get('type')=='text' and isinstance(block.get('text'),str)
                    for block in content)), 'Only text-only conversational content is admitted.'
        normalized=[prepare(messages,[]) for messages in batches]
        status['normalized_calls']+=1;status['normalized_messages']+=sum(map(len,batches))
        return original(normalized if batched else normalized[0],**kwargs)
    processor.apply_chat_template=wrapped

'''


def ref(path):
    raw=path.read_bytes()
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))


def run():
    began=time.monotonic()
    assert not PROOF.exists() and not PREP.exists()
    old=(HERE/'baseline32k-unsloth-GRPO-functional-v1.py').read_text()
    assert hashlib.sha256(old.encode()).hexdigest()=='ee5afa31da7c7b5a1ca4b7dc13cd6a72d58c5cad8fbca4b657aa3d691fdaf367'
    edits=[('GRPO-functional-v1','GRPO-functional-v2'),('import time\n','import time\nimport traceback\n'),
        ('def run():\n',ADAPTER+'def run():\n'),
        ("        trainable={name:p", "        from trl.data_utils import prepare_multimodal_messages\n"
         "        data_utils=Path('/env/venv/lib/python3.12/site-packages/trl/data_utils.py')\n"
         "        assert hashlib.sha256(data_utils.read_bytes()).hexdigest()=='bd7aef45dd71485bc3dfc414e2aaa737da5a6538ececf095a27ef58ca4f9c9e7'\n"
         "        bind_text_processor(tokenizer,prepare_multimodal_messages,result)\n        trainable={name:p"),
        ("error=type(error).__name__+': '+str(error)[:4096])", "error=type(error).__name__+': '+str(error)[:4096],traceback=traceback.format_exc()[-32768:])")]
    new=old;counts=[]
    for before,after in edits:
        count=new.count(before);assert count==(4 if before=='GRPO-functional-v1' else 1),(before,count)
        counts.append(count);new=new.replace(before,after)
    inverse=new
    for before,after in reversed(edits):inverse=inverse.replace(after,before)
    assert inverse==old
    compile(ast.parse(new),str(WORKER),'exec')
    WORKER.write_text(new)
    spec=importlib.util.spec_from_file_location('_functional2_cpu_source',WORKER)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Execute the exact exported TRL normalizer, without importing the framework.
    tree=ast.parse((EXPORT/'data_utils.py').read_text())
    normalizer=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='prepare_multimodal_messages')
    scope={'copy':copy,'Any':Any,'__name__':'_exact_TRL_CPU_source'};exec(compile(ast.Module(body=[normalizer],type_ignores=[]),str(EXPORT/'data_utils.py'),'exec'),scope)
    prepare=scope['prepare_multimodal_messages']
    # Reproduce the exact Transformers tokenize=True visual scan at the failing source seam.
    processor_tree=ast.parse((EXPORT/'processing_utils.py').read_text())
    method=next(n for n in ast.walk(processor_tree) if isinstance(n,ast.FunctionDef) and n.name=='apply_chat_template')
    statement=next(n for n in ast.walk(method) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='visuals' for t in n.targets))
    def scan(messages):
        for message in messages:exec(compile(ast.Module(body=[statement],type_ignores=[]),'<actual HF visual scan>','exec'),{'message':message})
    official=(HERE/'baseline32k-unsloth-GRPO-official-v1.py').read_bytes();program,changes=module.program(official)
    original_tree=ast.parse(official.decode());prompt_node=next(n for n in original_tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='prompt' for t in n.targets))
    assert isinstance(prompt_node.value,ast.Call) and isinstance(prompt_node.value.func,ast.Attribute)
    assert prompt_node.value.func.attr=='strip' and not prompt_node.value.args and not prompt_node.value.keywords
    prompt=ast.literal_eval(prompt_node.value.func.value).strip()
    cases=[[{'role':'user','content':prompt}],
        [{'role':'system','content':[{'type':'text','text':'  Follow the instructions.\n'}]},{'role':'user','content':' A\nB '},{'role':'assistant','content':'done'}],
        [{'role':'user','content':' A\nB '},{'role':'assistant','content':'done'}],
        [{'role':'user','content':[{'type':'text','text':'already structured'}]}]]
    try:scan(cases[0]);raise AssertionError('Original failure not reproduced')
    except TypeError as error:assert str(error)=="string indices must be integers, not 'str'"
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    template=ImmutableSandboxedEnvironment().from_string((HERE/'baseline32k-unsloth-E2B-official-sidecars-v1/chat_template.jinja').read_text())
    class Processor:
        def apply_chat_template(self,conversation,**kwargs):
            if kwargs.get('tokenize') is True:
                batch=conversation if isinstance(conversation[0],list) else [conversation]
                for messages in batch:scan(messages)
            return conversation
    instance=Processor();audit={};module.bind_text_processor(instance,prepare,audit)
    rendering=[]
    for case in cases:
        retained=copy.deepcopy(case);normalized=instance.apply_chat_template(case,tokenize=True)
        assert case==retained and instance.apply_chat_template(case,tokenize=False) is case
        for add in (False,True):
            before=template.render(messages=case,bos_token='<bos>',add_generation_prompt=add)
            after=template.render(messages=normalized,bos_token='<bos>',add_generation_prompt=add)
            assert before==after;rendering.append(dict(bytes=len(before.encode()),sha256=hashlib.sha256(before.encode()).hexdigest()))
    batch=[cases[0],cases[1]];assert len(instance.apply_chat_template(batch,tokenize=True))==2
    for content in ([{'type':'image','image':'unsupported'}],42,[{'type':'text','text':4}]):
        try:instance.apply_chat_template([{'role':'user','content':content}],tokenize=True);raise RuntimeError('Unsupported content accepted')
        except AssertionError:pass
    system_string=[{'role':'system','content':'Follow the instructions.'},{'role':'user','content':'A'}]
    system_normalized=prepare(system_string,[])
    system_before=template.render(messages=system_string,bos_token='<bos>',add_generation_prompt=True)
    system_after=template.render(messages=system_normalized,bos_token='<bos>',add_generation_prompt=True)
    assert system_before!=system_after
    try:instance.apply_chat_template(system_string,tokenize=True);raise RuntimeError('Unequal system-string normalization accepted')
    except AssertionError:pass
    old_program,_=module.program(official)
    assert old_program.replace('GRPO-functional-v2','GRPO-functional-v1')==import_old_program(official)
    assert RECEIPT.stat().st_size<2**20
    actual=json.loads(RECEIPT.read_text());inside=actual['inside_receipt']
    assert not actual['passed'] and inside['error']=="TypeError: string indices must be integers, not 'str'"
    assert not inside['steps'] and not inside['rewards'] and not inside['loss_inputs'] and inside['genuine_GRPO_updates']==0
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    proof=dict(passed=True,worker=ref(WORKER),protected_v1=ref(HERE/'baseline32k-unsloth-GRPO-functional-v1.py'),
        actual_failure=ref(RECEIPT),retained_v1_updates=0,cause='Official conversational strings reach ProcessorMixin tokenize=True visual scan without text-block normalization.',
        source_inverse=True,edit_counts=counts,exact_TRL_normalizer=ref(EXPORT/'data_utils.py'),exact_HF_scan=ref(EXPORT/'processing_utils.py'),
        exact_generated_trainer=ref(EXPORT/'UnslothGRPOTrainer.py'),original_failure_reproduced=True,
        exact_rendered_text_equal=True,rendered_cases=rendering,dataset_rewards_model_loss_sampling_scheduler_unchanged=True,
        unsupported_shapes_rejected=True,tokenize_false_original_identity=True,input_not_mutated=True,batch_contract_checked=True,
        string_system_rendering_different_and_rejected=True,structured_text_system_rendering_equal=True,
        traceback_capture=True,default_off=json.loads(default.stdout),actual_frameworks_GPU_Docker_model_calls=0,
        selected_program_sha256=hashlib.sha256(program.encode()).hexdigest(),seconds=time.monotonic()-began)
    PROOF.write_text(json.dumps(proof,indent=2)+'\n')
    prep=json.loads((HERE/'baseline32k-unsloth-GRPO-functional-PREP-v1.json').read_text())
    prep['schema']='baseline32k_unsloth_GRPO_functional_PREP_v2'
    prep['source_sha256'].update({str(WORKER):ref(WORKER)['sha256'],str(PROOF):ref(PROOF)['sha256'],str(Path(__file__).resolve()):ref(Path(__file__).resolve())['sha256'],str(RECEIPT):ref(RECEIPT)['sha256']})
    for p in EXPORT.iterdir():
        if p.is_file():prep['source_sha256'][str(p)]=ref(p)['sha256']
    prep['worker']=ref(WORKER);prep['CPU_source_proof']=ref(PROOF)
    prep['compatibility_delta']=dict(proof=ref(PROOF),per_instance_text_processor_only=True,environment_source_mutations=0,
        original_failure_retained=ref(RECEIPT),tokenize_true_only=True,unsupported_multimodal_rejected=True,
        declared_separate_cohort='Official default4096 matrix GRPO with text-processor compatibility adapter, inherited optional-availability fix and RO local transport.')
    prep['root_only_runtime']['working_directory']='/env/receipts/GRPO-functional-v2-work'
    prep['root_only_runtime']['inside_receipt']='/env/receipts/GRPO-functional-v2.json'
    prep['root_only_runtime']['environment']={k:v.replace('GRPO-functional-v1','GRPO-functional-v2')
        for k,v in prep['root_only_runtime']['environment'].items()}
    PREP.write_text(json.dumps(prep,indent=2)+'\n')
    print(json.dumps(dict(passed=True,worker=ref(WORKER),proof=ref(PROOF),PREP=ref(PREP),seconds=proof['seconds'])))


def import_old_program(raw):
    spec=importlib.util.spec_from_file_location('_functional1_cpu_source',HERE/'baseline32k-unsloth-GRPO-functional-v1.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.program(raw)[0]


if __name__=='__main__':run()
