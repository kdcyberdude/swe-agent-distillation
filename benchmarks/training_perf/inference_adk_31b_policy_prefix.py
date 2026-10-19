"""Original sensitive prefix with native deterministic Inductor compilation."""
import argparse
import json
from pathlib import Path

import inference_adk_31b_prefix_replay as replay
from inference_adk_request_screen import post,sha

POLICY=dict(TORCHINDUCTOR_DETERMINISTIC='1',TORCHINDUCTOR_BATCH_INVARIANT='1',VLLM_BATCH_INVARIANT='0')
EXTENSION='inference_31b_policy_witness.PolicyWitness'


def contract(spec):
    cache=replay.diagnostic.contract(spec);path=Path(spec['policy_witness_module'])
    if path.parent!=Path(spec['scheduler_module']).parent or sha(path)!=spec['policy_witness_module_sha256']:
        raise ValueError('Native-policy witness changed or is outside the mounted bundle')
    return cache


def verify_policy(rows):
    if len(rows)!=6 or {r['worker_rank'] for r in rows}!=set(range(6)):
        raise ValueError('Require all six native worker policies')
    expected=dict(batch_invariant=True,effective_deterministic=True,global_deterministic=False,deterministic_env='1',batch_invariant_env='1',
        vllm_batch_invariant=False,vllm_batch_invariant_env='0',model_dtype='torch.bfloat16')
    for row in rows:
        actual=row.get('compiler_policy',{})
        # Dynamo restores the prior global flag, resetting config.deterministic;
        # native codegen still enables deterministic kernels via batch_invariant.
        if type(actual.get('deterministic')) is not bool or {k:v for k,v in actual.items() if k!='deterministic'}!=expected:
            raise ValueError('Actual worker compiler policy or BF16 precision differs')


def configure(benchmark,spec,cache,*,policy=POLICY,extension=EXTENSION):
    replay.diagnostic.canary.target.configure(benchmark,spec,cache);normalize=benchmark.normalize;docker=benchmark.docker_command
    def observed(config,prepared=None):
        value=normalize(config,prepared);i=value['vllm_extra_args'].index('--worker-extension-cls')
        value['vllm_extra_args'][i+1]=extension;return value
    def native_policy(config,prepared,directory,name):
        command=docker(config,prepared,directory,name);index=command.index('--entrypoint')
        if any(v.startswith(key+'=') for key in policy for v in command[:index]):raise ValueError('Conflicting native compiler environment')
        command[index:index]=[part for key,value in policy.items() for part in ('-e',key+'='+value)];return command
    benchmark.normalize=observed;benchmark.docker_command=native_policy


def screen(selected,config,directory,worker,*,clock,spec):
    folder=directory/'native_policy';folder.mkdir()
    def observe(name):
        reply=post(config['port'],'collective_rpc',dict(method='gemma31b_partition_witness',timeout=30))
        (folder/(name+'.json')).write_text(json.dumps(reply,indent=2)+'\n')
        verify_policy(reply['results']);replay.diagnostic.canary.target.partition.verify_placement(reply['results'],spec['pp_layer_partition'])
    observe('before')
    result=replay.screen(selected,config,directory,worker,clock=clock,spec=spec)
    observe('after');result['native_compiler_policy_verified_on_all_workers']=True
    for path in (directory/'prefix_replay/result.json',directory/'summary.json'):path.write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    cache=contract(spec)
    def setup(benchmark):
        configure(benchmark,spec,cache);benchmark.campaign=lambda *a,**kw:screen(*a,**kw,spec=spec)
    replay.diagnostic.canary.target.partition.original.pipeline.native.run(args,spec,configure=setup)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args();run(args,json.loads(args.spec.read_text()))
