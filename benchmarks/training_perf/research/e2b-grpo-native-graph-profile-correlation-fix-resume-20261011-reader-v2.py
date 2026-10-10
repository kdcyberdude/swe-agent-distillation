"""Default-off correlation repair; actual metadata and one trace pass need a root permit."""
import hashlib
from pathlib import Path

_V1=Path(__file__).resolve().parent/'e2b-grpo-native-graph-profile-readout-next-resume-20261011-reader-v1.py'
_V1_SHA='e1b054d436b8866be1d211d85d6662637f2e1c83772acdc2aa5a542a84ca627e'
_V1_BYTES=24599
_BEFORE="""        if any(lb[0]>b[0] or launch.get('args',{}).get('device',0)!=0 for launch,lb in found):
            conflicts+=1;continue
        launch_linked+=1
        owners={m['name'] for launch,lb in found for m,mb in model
                if launch.get('pid')==m.get('pid') and launch.get('tid')==m.get('tid') and mb[0]<=lb[0]<=lb[1]<=mb[1]}
        if len(owners)==1:model_linked+=1;linked_ns+=b[1]-b[0]
        elif len(owners)>1:conflicts+=1
"""
_AFTER="""        if any(lb[0]>b[0] or launch.get('args',{}).get('device',0)!=0 for launch,lb in found):
            conflicts+=1;continue
        lanes=[(launch.get('pid'),launch.get('tid')) for launch,lb in found]
        if any(any(type(v) not in (int,str) or type(v) is str and not v for v in lane) for lane in lanes) or len(set(lanes))!=1:
            conflicts+=1;continue
        compatible=len(found)==1
        if len(found)==2 and {launch['cat'] for launch,lb in found}=={'cuda_runtime','cuda_driver'}:
            a,c=found[0][1],found[1][1]
            compatible=a[0]<=c[0]<=c[1]<=a[1] or c[0]<=a[0]<=a[1]<=c[1]
        if not compatible:
            conflicts+=1;continue
        launch_linked+=1
        owners=[[(m.get('pid'),m.get('tid'),mb[0],mb[1]) for m,mb in model
                 if launch.get('pid')==m.get('pid') and launch.get('tid')==m.get('tid') and mb[0]<=lb[0]<=lb[1]<=mb[1]]
                for launch,lb in found]
        if all(len(row)==1 for row in owners) and len({row[0] for row in owners})==1:
            model_linked+=1;linked_ns+=b[1]-b[0]
        elif any(owners):conflicts+=1
"""
_SEAMS=(
    ("PREFIX='e2b-grpo-native-graph-profile-readout-next-resume-20261011-'", "PREFIX='e2b-grpo-native-graph-profile-correlation-fix-resume-20261011-'",1),
    ('actual-report-v1.json','actual-report-v2.json',2),
    ('actual-failure-v1.json','actual-failure-v2.json',1),
    (_BEFORE,_AFTER,1),
    ('Exact device correlation -> recorded launch -> same host lane native execute annotation; GPU may outlive asynchronous CPU bracket',
     'Exact device correlation -> one host lane and unique annotation occurrence (pid/tid/interval); ambiguous ownership stays unknown; GPU may outlive asynchronous CPU bracket',1),
)

def _compose_source(raw):
    if len(raw)!=_V1_BYTES or hashlib.sha256(raw).hexdigest()!=_V1_SHA:
        raise ValueError('Exact frozen V1 decoder source')
    original=raw.decode();source=original
    for before,after,count in _SEAMS:
        if source.count(before)!=count:raise ValueError('Exact unique correlation repair seam')
        source=source.replace(before,after)
    inverse=source
    for before,after,count in reversed(_SEAMS):
        if inverse.count(after)!=count:raise ValueError('Exact inverse repair seam')
        inverse=inverse.replace(after,before)
    if inverse!=original:raise ValueError('Whole original source inverse')
    return source

_rendered_source=_compose_source(_V1.read_bytes())
exec(compile(_rendered_source,str(_V1)+':exact_correlation_fix_v2','exec'),globals())
