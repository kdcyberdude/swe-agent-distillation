"""Actual-gradient diagnostic hash sampling screen; every native training check retained."""
from pathlib import Path

import small_sft62_gradient_graph_probe as control
from small_sft62_sustained_worker import replace_exact


def compare_unsampled(torch,parameters,names,validation,device):
    before=original.native(torch,parameters,names,True,1,device)
    after=validation(torch,parameters,names,True,3,device)
    assert after[0] is None and not after[2] and torch.equal(before[1],after[1]) and before[3]==after[3]
    unchanged=original.native(torch,parameters,names,True,1,device)
    assert before[0].hexdigest()==unchanged[0].hexdigest()
    assert all(torch.equal(before[2][k],unchanged[2][k]) for k in before[2])
    return dict(native_norm_count_exact=True,gradient_hash_is_null=True,all100_gradient_bytes_unchanged=True)


text=replace_exact(Path(control.__file__).read_text(),[
    ('import small_sft62_gradient_graph as candidate','import small_sft62_gradient_sampling as candidate'),
    ('        result=function(torch,parameters,names,True,2,device)',
     '        result=function(torch,parameters,names,True,3,device)'),
    ('        actual=compare(torch,parameters,names,validation,device)',
     '        actual=compare(torch,parameters,names,validation,device)\n        actual_unhashed=compare_unsampled(torch,parameters,names,validation,device)'),
    ("        assert active['active_A']==sum('lora_A' in name for name in names)",
     "        assert active['active_A']==sum('lora_A' in name for name in names)\n        dense_unhashed=compare_unsampled(torch,parameters,names,validation,device)"),
    ('            try:function(torch,parameters,names,True,2,device)',
     '            try:function(torch,parameters,names,True,3,device)'),
    ('            exact_actual=actual,synthetic_dense_A=active,synthetic_allzero=zero,nonfinite_rejected=True,',
     '            exact_actual=actual,actual_unhashed=actual_unhashed,synthetic_dense_A=active,dense_unhashed=dense_unhashed,synthetic_allzero=zero,nonfinite_rejected=True,'),
    ('            native_operations_captured=True,peak_reserved_bytes=',
     '            native_training_operations_unchanged=True,diagnostic_hash_sampling=True,peak_reserved_bytes='),
    ('Retained actual100gradient validation, both GPU classes.15complete validation/hash/norm-read calls per bracket, all warmup/capture outside timing; no model/600 or training-quality claim.',
     'Retained actual100gradient validation both classes.15native-hashed/unsampled/native-hashed checks per bracket, complete norm-read/fence warmup outside timing. Every finite/activeA/FP64norm/clip check remains; only diagnostic SHA256/CPU raw copy omitted at unsampled steps, null recorded. Actual same-input norm/count/clipped-objective data unchanged; no model/600 or quality claim.')])
exec(compile(text,__file__+':probe','exec'),globals())
