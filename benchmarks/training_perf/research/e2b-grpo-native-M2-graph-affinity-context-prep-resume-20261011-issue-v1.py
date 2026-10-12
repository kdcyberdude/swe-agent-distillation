"""Default-off root issuer: exact graph2 authority with fresh diagnostic identities."""
import argparse,hashlib,sys
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-graph-affinity-context-prep-resume-20261011-'
OLD=H/'e2b-grpo-native-M2-graph-root-review-resume-20261011-issue-v1.py'
PREP_SHA='3d50f604fa83845b07fae371df7925ab89bc87f9456675f1aea4423fecc18cff'
ASSEMBLY_SHA='b6189b7ff6f3e714356eb7c050d04b95cb2253fde768206f9b382917f652134c'
def source():
    raw=OLD.read_bytes();assert hashlib.sha256(raw).hexdigest()=='64414cb91fb20d37d9842cd81795213c31919a8529d872a43d9fb07883f67ca0'
    module=ModuleType('_frozen_graph2_issuer');module.__file__=str(OLD);exec(compile(raw,str(OLD),'exec'),vars(module))
    before,_,_=module.source();code=before
    seams=[
        ("P = 'e2b-grpo-native-M2-graph-root-review-resume-20261011-'+os.sys.argv[1]+'-root-'","P = '"+P+"'+os.sys.argv[1]+'-root-'"),
        ("REVIEW = 'e2b-grpo-native-M2-graph-root-review-resume-20261011-'","REVIEW = '"+P+"independent-'"),
        ("Q = 'e2b-grpo-native-M2-graph-prep-resume-20261011-'","Q = '"+P+"'"),
        ('9f96eeb20d2e6a0f54fee44db427a74006e247039a85fa38f8543b47c8640136',PREP_SHA),
        ('e2b-grpo-native-M2-graph-assembly-resume-20261011-assemble-v1.py',P+'assemble-v1.py')]
    for (a,b),count in zip(seams,(1,1,1,1,2)):assert code.count(a)==count;code=code.replace(a,b)
    inverse=code
    for a,b in reversed(seams):inverse=inverse.replace(b,a)
    assert inverse==before;return code,before,seams
def namespace(schedule):
    assert schedule in ('serial','concurrent')
    path=H/(P+'assemble-v1.py');raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==ASSEMBLY_SHA
    module=ModuleType('_private_affinity_context_assembly');module.__file__=str(path);exec(compile(raw,str(path),'exec'),vars(module))
    prior=sys.argv
    try:
        sys.argv=[str(Path(__file__).resolve()),schedule]
        ns=dict(__name__='_root_affinity_context_issuer',__file__=str(Path(__file__).resolve()),_graph_assembly=module)
        code,_,_=source();exec(compile(code,str(OLD)+':fresh_diagnostic_identities','exec'),ns);return ns
    finally:sys.argv=prior
def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--issue',action='store_true');parser.add_argument('--schedule',choices=('serial','concurrent'))
    args=parser.parse_args()
    if not args.issue:
        assert args.schedule is None;print('DEFAULT_OFF_AFFINITY_CONTEXT_ROOT_ISSUER');return
    assert args.schedule;namespace(args.schedule)['main']()
if __name__=='__main__':main()
