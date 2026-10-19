"""Actual represented-score FP64/zero/outlier screen for reciprocal P/dS.

Native byte differences are retained as diagnostics for this FP32 rounding
change. Both consumed BF16 high planes and FP32 P/delta/dS must pass the
original FP64 gates. A first largest-shape cost failure stops the operation
before the remaining34-case proof; no model or training credit is admitted.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_recompute_PDS_probe as parent
    from . import large_sft_reciprocal_PDS as candidate
except ImportError:
    import large_sft_recompute_PDS_probe as parent
    import large_sft_reciprocal_PDS as candidate

base=parent.base
SEAMS=(
    ('    assert card in (2,5)','    assert card in (3,0)'),
    ("    cases.extend([(0,32212,'dense',True),(0,32212,'zero',False)])",
     "    cases.extend([(0,32212,'dense',True),(0,32212,'zero',False)])\n"
     "    cases.sort(key=lambda row:(row!=(0,32212,'actual',False),row))"),
    ("            ('derivative',proposed[5],derivative_reference))}",
     "            ('derivative',proposed[5],derivative_reference),\n"
     "            ('probability_high',proposed[0],probability_reference),\n"
     "            ('derivative_high',proposed[2],derivative_reference))}\n"
     "        causal_zero=not bool(proposed[0].masked_select(~mask).count_nonzero()) and not bool(proposed[4].masked_select(~mask).count_nonzero())\n"
     "        zero_pass=kind!='zero' or all(not bool(value.count_nonzero()) for value in (proposed_delta,proposed[2],proposed[5]))"),
    ('        passed = all(bits) and delta_bits and all(m[\'finite\']',
     '        passed = causal_zero and zero_pass and all(m[\'finite\']'),
    ('            comparisons_FP64=checks,passed=passed)',
     '            comparisons_FP64=checks,passed=passed,native_byte_comparisons_diagnostic_only=True,\n'
     '            causal_probability_zeros_exact=causal_zero,zero_incoming_derivatives_exact=zero_pass)'),
    ("        assert passed,'Fixed native-byte or FP64 score/delta/PDS gate failed'",
     "        assert passed,'Original fixed FP64/zero/outlier score/delta/PDS gate failed'"),
    ('        control_time = timing.timed(torch,control)\n'
     '        candidate_time = timing.timed(torch,proposed)\n',
     "        times={'control':[],'candidate':[]}\n"
     "        for rotation in range(3):\n"
     "            for name in (('control','candidate') if rotation%2==0 else ('candidate','control')):\n"
     "                times[name].append(timing.timed(torch,control if name=='control' else proposed))\n"
     "        control_time=sorted(times['control'],key=lambda row:row['median_seconds'])[1]\n"
     "        candidate_time=sorted(times['candidate'],key=lambda row:row['median_seconds'])[1]\n"
     "        row['rotated_timing_rounds']=times\n"),
    ('        del logits,go,dp,statistics\n',
     "        del logits,go,dp,statistics\n"
     "        if len(report['cases'])==1 and row['pipeline_speedup']<1.10:\n"
     "            report.update(rejected_for_cost=True,decision='Stop largest actual packing case below1.10x; no remaining cases or model admitted.')\n"
     "            publish();signal.alarm(0);return\n"),
    ("schema='large_sft_recompute_high_PDS_screen_v1'","schema='large_sft_reciprocal_high_PDS_screen_v1'"),
)


def source():
    original=parent.source();changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    restored=changed
    for before,after in reversed(SEAMS):restored=restored.replace(after,before,1)
    assert restored==original,'Retain all34 actual/dense/zero/tail cases and original FP64 tolerances'
    return changed


_scope={**parent._scope,'candidate':SimpleNamespace(bind=candidate.bind,parent=parent._scope['candidate'].parent),
    '_current':candidate.parent,'__doc__':__doc__}
exec(compile(source(),__file__+':fixed_FP64_reciprocal_screen','exec'),_scope)
run=_scope['run']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(base.read(args.plan),args.output)
