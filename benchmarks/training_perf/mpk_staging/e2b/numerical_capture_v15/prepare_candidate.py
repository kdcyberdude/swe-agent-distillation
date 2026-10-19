"""Create a NEW private V4-derived observer candidate; no admission/execution."""
import argparse,hashlib,json,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
OLD=ART/'e2b_mpk_screen_candidate_v4'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,row):path.write_text(json.dumps(row,indent=2)+'\n')
def prepare(bundle,output,label):
    if bundle.exists() or output.exists():raise ValueError('new immutable paths required')
    oldspec=json.loads((OLD/'screen_spec.json').read_text())
    for name,digest in oldspec['source_sha256'].items():
        if sha(name)!=digest:raise ValueError('original candidate pin changed: '+name)
    shutil.copytree(OLD,bundle)
    for name in ('capture.py','compiled_buffers.py','early_observer.py','native_worker.py'):
        shutil.copyfile(HERE/name,bundle/'numerical'/name)
    screen=bundle/'controller/screen.py';text=screen.read_text()
    marker="config=copy.deepcopy(data['config']);config['worker_extension_cls']='capture.E2BNumericalCapture'"
    if text.count(marker)!=1:raise ValueError('actual V4 controller changed')
    text=text.replace(marker,marker+";config['worker_cls']='native_worker.E2BObservedWorker'")
    marker=' from vllm import LLM,SamplingParams'
    if text.count(marker)!=1:raise ValueError('actual native import boundary changed')
    text=text.replace(marker," # Original IR omits observer copies; never load it for instrumented graph.\n os.environ['VLLM_CACHE_ROOT']='/out/generation/observer_graph_cache_v15'\n"+marker)
    marker="captured=llm.collective_rpc('e2b_numerical_take')"
    if text.count(marker)!=1:raise ValueError('actual native take boundary changed')
    text=text.replace(marker,"captured=llm.collective_rpc('e2b_numerical_take',args=(len(data['requests'][2]['prompt_token_ids'])+len(native_target['token_ids'])-2,len(native_target['token_ids'])))")
    marker="  if len(captured)!=1 or len(captured[0])!=8:raise ValueError('actual eight-record native numerical capture required')"
    if text.count(marker)!=1:raise ValueError('actual capture cardinality gate changed')
    text=text.replace(marker,marker+"\n  write(output/'native_observer_provenance.json',{name:{key:row[key] for key in ('module','kind','dispatch','completed_native_invocations','actual_epoch','actual_position')} for name,row in captured[0].items()})")
    text=text.replace("'new_extension_only':True","'new_extension_only':False,'early_copy_observer':True,'native_arithmetic_unchanged':True,'compiled_IR_cache_reuse':False")
    screen.write_text(text)
    def relocate(value):
        if isinstance(value,str):return value.replace(str(OLD),str(bundle)).replace(oldspec['output_dir'],str(output)).replace(oldspec['queue_label'],label)
        if isinstance(value,list):return [relocate(v) for v in value]
        if isinstance(value,dict):return {relocate(k):relocate(v) for k,v in value.items()}
        return value
    for name in ('factory_spec.json','numerical_factory_spec.json','screen_spec.json'):
        row=relocate(json.loads((OLD/name).read_text()))
        # Pin the new actual observer sources; preserve every external stage/control pin.
        for source in list(row['source_sha256']):row['source_sha256'][source]=sha(source)
        for source in (bundle/'numerical').glob('*.py'):row['source_sha256'][str(source)]=sha(source)
        write(bundle/name,row)
    spec=json.loads((bundle/'screen_spec.json').read_text())
    # Factory specs changed above; bind their final bytes, not old copied hashes.
    for key in ('factory_spec_path','numerical_factory_spec_path'):spec['source_sha256'][spec[key]]=sha(spec[key])
    spec['container_name']='e2b-mpk-observer-v15'
    write(bundle/'screen_spec.json',spec)
    # Old argv embeds old spec digest. Keep it as provenance only; regenerate
    # exact new command from the actual pinned controller's CPU-only function.
    (bundle/'unadmitted_command.json').unlink()
    import importlib.util,sys
    sys.path.insert(0,str(bundle/'controller'))
    info=importlib.util.spec_from_file_location('private_observer_screen',screen);module=importlib.util.module_from_spec(info);info.loader.exec_module(module)
    from gates import read_spec
    read_spec(bundle/'screen_spec.json',sha(bundle/'screen_spec.json'))
    command=module.build_command(spec,bundle/'screen_spec.json',sha(bundle/'screen_spec.json'))
    write(bundle/'unadmitted_command.json',{'command':command,'GPU_admitted':False,'GPU_executed':False,'requires':'actual CPU-image import/compile-observer contract and primary review'})
    return spec
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--label',required=True);args=parser.parse_args();prepare(args.bundle,args.output,args.label)
