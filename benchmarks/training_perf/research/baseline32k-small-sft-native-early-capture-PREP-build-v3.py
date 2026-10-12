"""Fresh label/AP routes and explicit original queue allocator envelope only."""
import argparse
worker=__import__('baseline32k-small-sft-native-early-capture-worker-v3')
prior=__import__('baseline32k-small-sft-native-early-capture-PREP-build-v1')
HERE,ROOT=worker.HERE,worker.ROOT
EDITS=[("worker.PREFIX+'CPUproof-v1.json'","worker.PREFIX+'CPUproof-v3.json'",1),
    ("worker.PREFIX+name+'-v1.py'","worker.PREFIX+name+'-v3.py'",1),
    ("schema='baseline32k_small_SFT_native_early_capture_PREP_v1'","schema='baseline32k_small_SFT_native_early_capture_PREP_v3'",1),
    ("job_label='baseline32k-small-SFT-native-early-capture-v1'","job_label='baseline32k-small-SFT-native-early-capture-v3'",1)]
prepared=worker.observer.private(prior.build,None,EDITS,globals_override=dict(worker=worker))

def build():
    plan=prepared();old=worker.read(HERE/(worker.PREFIX+'PREP-v2.json'));sources=dict(old['source_sha256'])
    for name,digest in plan['source_sha256'].items():
        worker.require(name not in sources or sources[name]==digest,'Unchanged prior source closure')
        sources[name]=digest
    proof_path=HERE/(worker.PREFIX+'allocator-launch-metadata-proof-v3.json');proof=worker.read(proof_path)
    worker.require(proof['passed'] and proof['existing_v2_routes_valid'],'Actual queue/controller allocator predicate proof')
    for path in [HERE/(worker.PREFIX+'PREP-v2.json'),HERE/(worker.PREFIX+'allocator-launch-metadata-proof-v3.py'),
        proof_path,HERE/(worker.PREFIX+'readout-v1.py'),HERE/(worker.PREFIX+'readout-v1.json')]:sources[str(path)]=worker.sha(path)
    worker.require(plan['operation']==old['operation'] and plan['cost']==old['cost'],
        'Identical native capture and original allocation/limits')
    plan['source_sha256']=sources
    plan['required_launch_environment']=proof['required_manifest_field']['environment']
    plan['retained_v2_failure']=dict(path=str(HERE/(worker.PREFIX+'readout-v1.json')),
        sha256=worker.sha(HERE/(worker.PREFIX+'readout-v1.json')),training_consumed=False,
        cause='Original allocator predicate rejected the launch before trainer startup; queue correctly cleared both inherited aliases.')
    plan['allocator_environment_proof']=dict(path=str(proof_path),sha256=worker.sha(proof_path))
    return plan

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--prepare',action='store_true')
    if parser.parse_args().prepare:worker.write(worker.PREP,build())
    else:print('{"default_off":true,"framework_imports":0,"GPU_calls":0,"payload_reads":0}')
