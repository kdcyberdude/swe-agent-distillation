from pathlib import Path

import small_sft62_gradient_abba as baseline
import small_sft62_interstep_profile as profile
import small_sft62_interstep_model as model
import small_sft62_interstep_run as reader


def test_host_marks_are_invertible_and_every_native_operation_is_preserved():
    here=Path(profile.__file__).parent
    for path in (here/'sft.py',here/'research/baseline32k-native-sft-loop-v1.py'):
        source=path.read_text();changed=profile.transform(source)
        inverse=''.join(line for line in changed.splitlines(True) if '_gradient_validation.mark(' not in line)
        assert inverse==baseline.transform(source)
        assert changed.count('_gradient_validation.mark(')==12
        compile(changed,'host_only_interstep_marks','exec')
    compile(model.rewrite((here/'small_sft_forward_cache_run.py').read_text()),'host_marks_model_recipe','exec')


def test_complete_gap_partition_conserves_every_host_nanosecond():
    events=[dict(repetition=i,stage=stage,ns=i*1000+j*10) for i in range(3) for j,stage in enumerate(reader.STAGES)]
    rows=reader.partition(events)
    assert len(rows)==2
    for row in rows:
        assert abs(sum(row['stages'].values())-row['seconds'])<1e-15
        assert row['stages']['begin_barrier']==1e-8
    validation=profile.Validation();validation.mark('entry',0);validation.mark('before_zero',0)
    assert validation.events[1]['ns']>=validation.events[0]['ns']
