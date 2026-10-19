"""Original paired public/frozen/reference gates, then native12/120s with column attention."""
import argparse
import hashlib
import json
from pathlib import Path

import inference_adk_31b_mtp4_pairs_cpu as parent

CONFIGURE,SCREEN=parent.configure,parent.screen
EXTENSION='inference_31b_value_columns_worker.ColumnCPUFeedbackWitness'


def configure(benchmark,spec,cache):
    CONFIGURE(benchmark,spec,cache);normalize=benchmark.normalize
    def configured(config,prepared=None):
        value=normalize(config,prepared);args=value['vllm_extra_args'];i=args.index('--worker-extension-cls')+1
        assert args[i]==parent.EXTENSION;args[i]=EXTENSION
        return value
    benchmark.normalize=configured


def witness(config,directory,edge):
    reply=parent.base.history.post(config['port'],'collective_rpc',dict(method='gemma31b_value_columns_witness',timeout=30))
    rows=reply['results'];assert {r['rank'] for r in rows}==set(range(6)) and len(rows)==6
    assert all(r['installed'] and r['native_delegate'] and r['value_parts']==4 and r['fixed_for_entire_engine'] for r in rows)
    (directory/f'value_columns_{edge}.json').write_text(json.dumps(reply,indent=2)+'\n')
    return rows


def screen(selected,config,directory,worker,*,clock,spec):
    witness(config,directory,'before')
    original=parent.base.campaign
    def checked_campaign(*args,**kwargs):
        rows=witness(config,directory,'after_frozen')
        assert all(r['selected_host_launches']>0 and any(shape[2]==2 for shape in r['selected_shapes']) for r in rows)
        return original(*args,**kwargs)
    parent.base.campaign=checked_campaign
    try:result=SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    finally:
        parent.base.campaign=original
        after=witness(config,directory,'after')
    assert all(r['selected_host_launches']>0 and any(shape[2]==2 for shape in r['selected_shapes']) for r in after)
    result['scope']+=(' Fixed four-column native2D attention for singleton/pure-pair five-query global512 groups. '
        'Kernel stays fixed through all phases; GPU/CPU/GPU names describe only feedback transport. '
        'Original8public/18frozen/cross6 gates precede native12/120s. No matched kernel on/off gain, '
        'full quality/native task quality/600s/50pct promotion.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    module=Path(spec['value_columns_worker_module'])
    assert module.parent==Path(spec['scheduler_module']).parent
    assert hashlib.sha256(module.read_bytes()).hexdigest()==spec['value_columns_worker_module_sha256']
    for name,digest in spec['value_columns_bundle_sha256'].items():
        assert Path(name).name==name and hashlib.sha256((module.parent/name).read_bytes()).hexdigest()==digest
    before=parent.configure,parent.screen
    parent.configure,parent.screen=configure,screen
    try:return parent.run(args,spec)
    finally:parent.configure,parent.screen=before


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
