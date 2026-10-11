"""Default-off root-only fresh graph2 serial/concurrent authority construction."""
import argparse
import hashlib
from pathlib import Path
import sys
from types import ModuleType

H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-graph-root-review-resume-20261011-'
G='e2b-grpo-native-M2-graph-prep-resume-20261011-'
A='e2b-grpo-native-M2-graph-assembly-resume-20261011-'
OLD=H/'e2b-grpo-native-M2-passive-root-resume-20261011-issue-v2.py'
OLD_SHA='61ad2b91422d4fca5991706b8208674f8bd84be843d077c325ca5b29e3f81739'
ASSEMBLY_SHA='30b73190896f97afd0ec27852c619c1644d2c1beb1dd632b620d52e649c5dc94'

def source():
    raw=OLD.read_bytes();assert hashlib.sha256(raw).hexdigest()==OLD_SHA
    before=raw.decode();code=before
    seams=[
      ("P = 'e2b-grpo-native-M2-passive-'+os.sys.argv[1]+'-root-resume-20261011-'", "P = '"+P+"'+os.sys.argv[1]+'-root-'"),
      ("REVIEW = 'e2b-grpo-native-M2-passive-review-resume-20261011-'", "REVIEW = '"+P+"'"),
      ("Q = 'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'", "Q = '"+G+"'"),
      ("preparation-v2.json", "preparation-v1.json"),
      ('26f405797e41307309d12452ccc562eefef50b7c4366ef6943249bd5dc470538','9f96eeb20d2e6a0f54fee44db427a74006e247039a85fa38f8543b47c8640136'),
      ("assert review['reviewed_source_sha256'] == preparation['source_sha256']", "assert all(review['reviewed_source_sha256'].get(k)==v for k,v in preparation['source_sha256'].items())"),
      ("schema='e2b_native_M2_passive_root_assembly_decision_v1'", "schema='e2b_native_M2_graph2_root_assembly_decision_v1'"),
      ("assembly_script=ref(H/(Q+'assemble-v2.py'))", "assembly_script=ref(H/'"+A+"assemble-v1.py')"),
      ("outputs={key:str(H/(P+suffix)) for key,suffix in\n            [('packet','packet-v2.json'),('authority','authority-v2.json'),('plan','plan-v2.json'),('manifest','manifest-v2.json'),('result','result-v2.json')]}", "outputs=_graph_assembly.output_paths(SCHEDULE)"),
      ("str(H/(Q+'assemble-v2.py'))", "str(H/'"+A+"assemble-v1.py')"),
      ("manifest=str(H/(P+'manifest-v2.json'))", "manifest=_graph_assembly.output_paths(SCHEDULE)['manifest']"),
    ]
    for a,b in seams:assert code.count(a)==1,a;code=code.replace(a,b,1)
    inverse=code
    for a,b in reversed(seams):assert inverse.count(b)==1,b;inverse=inverse.replace(b,a,1)
    assert inverse==before
    return code,before,seams

def namespace(schedule):
    assert schedule in ('serial','concurrent')
    path=H/(A+'assemble-v1.py');raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==ASSEMBLY_SHA
    module=ModuleType('_frozen_graph2_assembly');module.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(module))
    prior=list(sys.argv)
    try:
        sys.argv=[str(Path(__file__).resolve()),schedule]
        ns=dict(__name__='_root_graph2_fresh_issuer',__file__=str(Path(__file__).resolve()),_graph_assembly=module)
        code,_,_=source();exec(compile(code,str(OLD)+':graph2_identity_only','exec'),ns)
        return ns
    finally:sys.argv=prior

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--issue',action='store_true');parser.add_argument('--schedule',choices=('serial','concurrent'))
    args=parser.parse_args()
    if not args.issue:
        assert args.schedule is None
        print('DEFAULT_OFF_GRAPH2_ROOT_AUTHORITY; no owner/queue/GPU/model/service actions');return
    assert args.schedule
    # Original root main verifies CPU47/math1/empty CVD, fresh owners/queue/port,
    # unchanged model/adapter/interpreter stats, exact reviews and root cost.
    # It creates only fresh authority/decision records and invokes the frozen
    # source-bound assembly. It never enqueues a job or starts an actor.
    namespace(args.schedule)['main']()

if __name__=='__main__':main()
