"""Default-off exact M2 root authority constructor with qualified passive data."""
import copy
import hashlib
from pathlib import Path
from types import ModuleType

HERE=Path(__file__).resolve().parent
PREFIX='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'
OLD=HERE/'e2b-grpo-original-K6-native-M2-prep-resume-20261011-assemble-v1.py'
OLD_SHA='303bf625f1ebfa736e63c7fb791e7af6962d7f68dedc03784d2d76cb2b358d57'

def require(ok,message):
    if not ok:raise ValueError(message)

def controller():
    path=HERE/(PREFIX+'controller-v1.py');m=ModuleType('_passive_controller');m.__file__=str(path)
    exec(compile(path.read_bytes(),str(path),'exec'),vars(m));return m

def passive_template(prep,dispatch,context):
    require(prep['observer_mode']=='passive_host_metadata' and dispatch['request_schedule'] in ('serial','concurrent'),
        'Separate root-admitted passive schedule')
    controller().diagnostic_gate(context['diagnostic_qualification'],dispatch['diagnostic_prerequisite'],context['diagnostic_readout'])
    changed=copy.deepcopy(prep)
    changed['root_plan_skeleton'].update(diagnostic_prerequisite=dispatch['diagnostic_prerequisite'],request_schedule=dispatch['request_schedule'])
    changed['current_root_authority_skeleton'].update(native_M2_diagnostic_prerequisite=dispatch['diagnostic_prerequisite'])
    return changed

def source():
    raw=OLD.read_bytes();require(hashlib.sha256(raw).hexdigest()==OLD_SHA,'Exact original M2 root assembly')
    before=raw.decode();after=before
    seams=[("PREFIX='e2b-grpo-original-K6-native-M2-prep-resume-20261011-'","PREFIX='"+PREFIX+"'"),
        ('e2b-grpo-original-K6-native-M2-root-resume-20261011-','e2b-grpo-native-M2-passive-root-resume-20261011-'),
        ("schema']=='e2b_original_K6_native_M2_root_assembly_decision_v1'","schema']=='e2b_native_M2_passive_root_assembly_decision_v1'"),
        ("products=ns['construct'](prep,review,identity,original,dispatch,interpreter_identity,context,input_refs)",
         "products=ns['construct'](_passive_template(prep,dispatch,context),review,identity,original,dispatch,interpreter_identity,context,input_refs)"),
        ("prep=reads.metadata(prep_ref);review_ref=decision['independent_actor_review'];review=reads.metadata(review_ref)",
         "prep=reads.metadata(prep_ref);review_ref=decision['independent_actor_review'];review=reads.metadata(review_ref)\n    require(decision['diagnostic_prerequisite']==dispatch['diagnostic_prerequisite'] and decision['request_schedule']==dispatch['request_schedule'], 'Exact separately approved diagnostic and schedule')\n    diagnostic=reads.metadata(dispatch['diagnostic_prerequisite'])\n    diagnostic_readout=reads.metadata(diagnostic['request_readout'])"),
        ("products=construct(prep,review,identity,original,dispatch,interpreter,context,refs,prep_ref,review_ref)",
         "context.update(diagnostic_qualification=diagnostic,diagnostic_readout=diagnostic_readout)\n    refs['diagnostic_prerequisite']=dispatch['diagnostic_prerequisite'];refs['diagnostic_readout']=diagnostic['request_readout']\n    products=construct(prep,review,identity,original,dispatch,interpreter,context,refs,prep_ref,review_ref)"),
        ("schema='e2b_original_K6_native_M2_root_assembly_result_v1'","schema='e2b_native_M2_passive_root_assembly_result_v1'")]
    for a,b in seams:
        require(after.count(a)==1,'One passive authority binding seam');after=after.replace(a,b,1)
    restored=after
    for a,b in reversed(seams):restored=restored.replace(b,a,1)
    require(restored==before,'Whole M2 root authority source inverse; all current identities/owners/lease/stat/source guards retained')
    return after,before,seams

def namespace():
    code,_,_=source();ns=dict(__name__='_passive_current_root_constructor',__file__=str(Path(__file__).resolve()),_passive_template=passive_template)
    exec(compile(code,str(OLD)+':passive-authority-data-only','exec'),ns);return ns

if __name__=='__main__':namespace()['main']()
