"""Clone immutable V16 into corrected V18; CPU source preparation only."""
import argparse,ast,hashlib,importlib.util,json,shutil,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
OLD=ART/'e2b_mpk_screen_candidate_v16'
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
def prepare(bundle,output,label):
    if bundle.exists() or output.exists():raise ValueError('new immutable paths required')
    old=json.loads((OLD/'screen_spec.json').read_text())
    for path,digest in old['source_sha256'].items():
        if sha(path)!=digest:raise ValueError('V16 source changed: '+path)
    shutil.copytree(OLD,bundle,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(HERE/'early_observer.py',bundle/'numerical/early_observer.py')
    def relocate(value):
        if isinstance(value,str):return value.replace(str(OLD),str(bundle)).replace(old['output_dir'],str(output)).replace(old['queue_label'],label)
        if isinstance(value,list):return [relocate(x) for x in value]
        if isinstance(value,dict):return {relocate(k):relocate(v) for k,v in value.items()}
        return value
    for name in ('factory_spec.json','numerical_factory_spec.json','screen_spec.json'):
        spec=relocate(json.loads((OLD/name).read_text()))
        for path in spec['source_sha256']:spec['source_sha256'][path]=sha(path)
        write(bundle/name,spec)
    spec=json.loads((bundle/'screen_spec.json').read_text())
    for key in ('factory_spec_path','numerical_factory_spec_path'):spec['source_sha256'][spec[key]]=sha(spec[key])
    spec['container_name']='e2b-mpk-observer-v18';write(bundle/'screen_spec.json',spec)
    # Validate every changed pin and actual CPU-only controller command builder.
    sys.path.insert(0,str(bundle/'controller'))
    module_spec=importlib.util.spec_from_file_location('private_corrected_observer_screen',bundle/'controller/screen.py');screen=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(screen)
    from gates import read_spec
    read_spec(bundle/'screen_spec.json',sha(bundle/'screen_spec.json'))
    command=screen.build_command(spec,bundle/'screen_spec.json',sha(bundle/'screen_spec.json'))
    write(bundle/'unadmitted_command.json',{'command':command,'GPU_admitted':False,'GPU_executed':False,'requires':'primary CPU-image/newobserver check, independent review and queue admission'})
    for path in bundle.rglob('*.py'):ast.parse(path.read_text())
    changed=[str(p.relative_to(bundle)) for p in bundle.rglob('*') if p.is_file() and (not (OLD/p.relative_to(bundle)).exists() or sha(p)!=sha(OLD/p.relative_to(bundle)))]
    return {'parent':str(OLD),'candidate':str(bundle),'output':str(output),'queue_label':label,'spec_sha256':sha(bundle/'screen_spec.json'),'changed_files':changed,'source_pins':len(spec['source_sha256']),'all_source_pins_valid':all(sha(p)==d for p,d in spec['source_sha256'].items()),'both_factories_same_source_pins':json.loads((bundle/'factory_spec.json').read_text())['source_sha256']==json.loads((bundle/'numerical_factory_spec.json').read_text())['source_sha256'],'GPU_admitted':False,'Torch_imported':'torch' in sys.modules}
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--bundle',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--label',required=True);parser.add_argument('--receipt',type=Path,required=True);args=parser.parse_args();write(args.receipt,prepare(args.bundle,args.output,args.label))
