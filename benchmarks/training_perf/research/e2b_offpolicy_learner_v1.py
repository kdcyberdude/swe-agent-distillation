"""NEW explicit actual-q learner; immutable V3 update/export/restore reused.

Admission is stdlib-only before framework/model work. The original objective,
AdamW, fresh-state serialization, adapter load/export and RNG restoration are
unchanged. Whole-model backward and training quality remain unmeasured.
"""
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from e2b_offpolicy_admission_v1 import ARITHMETIC,CORE,CORE_SHA,PROTOCOL,load,preflight
from e2b_public_episode_v1 import require,sha

SOURCE=Path(__file__).with_name('e2b_full_cycle_learner_v3.py')
SOURCE_SHA='35ce78cf3b22876e080a0431000670ab2a1deb84131f193591970d7ddb71ad2b'


def core():
    require(sha(CORE)==CORE_SHA,'Prepared NEW actual-q core changed')
    api=load(CORE,'_e2b_offpolicy_bound_core')
    require(api.PROTOCOL==PROTOCOL and api.ARITHMETIC==ARITHMETIC,'Prepared core protocol/arithmetic changed')
    bindings=('native','validate_group','train_one_group','save_resume','restore_resume',
        'export_actor_adapter','full_cycle','validate_observed_density')
    return SimpleNamespace(**{name:partial(getattr(api,name),protocol=PROTOCOL) for name in bindings},
        expected_actor_shapes=api.expected_actor_shapes,PROTOCOL=PROTOCOL,ARITHMETIC=ARITHMETIC)


def prepared():
    require(sha(SOURCE)==SOURCE_SHA,'Immutable V3 learner changed')
    original=load(SOURCE,'_e2b_offpolicy_learner_original')
    original.core,original.preflight=core,preflight
    original.CORE,original.CORE_SHA,original.ARITHMETIC=CORE,CORE_SHA,ARITHMETIC
    original.write=_write
    return original


def _write(path,value):
    # Add identity without changing original loss/state/serialization operations.
    if Path(path).name in ('learner-result.json','arithmetic-context.json'):
        value={**value,'schema':'e2b_prospective_offpolicy_learner_v1','optimization_protocol':PROTOCOL,
            'arithmetic_mode':ARITHMETIC,'training_quality_qualified':False}
    prepared_write(path,value)


def prepared_write(path,value):
    # Original write uses exclusive creation and allow_nan=False.
    import json
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write('\n')


def run(args,packet,document):return prepared().run(args,packet,document)


if __name__=='__main__':prepared().main()
