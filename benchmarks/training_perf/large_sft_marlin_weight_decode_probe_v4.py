"""Exact native-repack words and same-run v4/v3 decoder costs; no model admission."""
import inspect
from pathlib import Path

try:
    from . import large_sft_marlin_weight_decode_probe as parent
    from . import large_sft_marlin_weight_decode_v4 as candidate
except ImportError:
    import large_sft_marlin_weight_decode_probe as parent
    import large_sft_marlin_weight_decode_v4 as candidate

current=candidate.parent
SEAMS=[("('existing_Marlin_decode',lambda:candidate.decode(packed,scales,indices,n=n,k=k,group_n=n))",
    "('current_v3_decode',lambda:current.decode(packed,scales,indices,n=n,k=k,group_n=n)),\n                ('candidate_v4_decode',lambda:candidate.decode(packed,scales,indices,n=n,k=k,group_n=n))")]


def source():
    original=inspect.getsource(parent.main);changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1;changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['Marlin_64x128_decoder_v4'] is True and plan['maximum_decode_to_current_cost_ratio']==.95
    proof=parent.base.read(plan['marlin_CPU_geometry']['path'])
    assert proof['all_v4_tile_coordinates_exact'] and proof['grouped_N_and_K_offsets_exact']
    for key,module in (('tested_decoder_source',candidate),('current_decoder_source',current)):
        row=plan[key];assert Path(row['path']).resolve()==Path(module.__file__).resolve()
        assert parent.base.sha(row['path'])==row['sha256']
    return plan


namespace={**parent.main.__globals__,'__doc__':__doc__,'candidate':candidate,'current':current,'validate_plan':validate_plan}
exec(compile(source(),__file__+':unchanged_words_three_same_operand_costs','exec'),namespace)
main=namespace['main']


if __name__=='__main__':main()
