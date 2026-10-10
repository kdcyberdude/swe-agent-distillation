"""Default-off indexed P2P attribution; new root raw-cost decision required."""
from pathlib import Path
import ast
from bisect import bisect_right
from collections import Counter
import hashlib
import json
import math
import os
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
V1=HERE/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-profile-trace-reader-v1.py'
V1_SHA='672419436ccbd73d69ceb2ff87db08a17a4643a646fa4104ba2d1eb44d8cebab'
PRIOR_TIMEOUT={'path':str(HERE/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-profile-trace-timeout-decision-v1.json'),
 'bytes':2736,'sha256':'29ed4f148ea1241eff07449e28bbaab38c10aa0cb4992105e959d8be6f8e61e1'}
QUERY_ABSOLUTE_TOLERANCE_SECONDS=1e-8  # Declared before any synthetic comparison.
Journal={'stream':None,'records':0,'bytes':0,'last_raw_bytes':0,'path':None,'started':None}


def require(ok,message):
    if not ok:raise ValueError(message)


def initialize_indexes_and_cost():
    COST.update(soft_deadline_seconds=280,progress_bytes=256*2**10,progress_records=256)
    TraceProgress.update(raw_EOF_completed=False)
    path=HERE/'sft31_current_cached6_profile_retained_readout_resume_20261009_v1.py'
    node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='merged')
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path)+':exact_retained_union','exec'),globals())


class CoverageIndex:
    """An immutable union and prefix measure built from a complete interval list."""
    builds=0
    def __init__(self,spans):
        CoverageIndex.builds+=1
        self.union=tuple(merged(spans));self.starts=tuple(a for a,b in self.union)
        total=0.;prefix=[]
        for a,b in self.union:prefix.append(total);total+=b-a
        self.prefix=tuple(prefix);self.covered_us=total
    def measure(self,t):
        i=bisect_right(self.starts,t)-1
        if i<0:return 0.
        a,b=self.union[i]
        return self.prefix[i]+max(0.,min(t,b)-a)
    def overlap(self,spans):
        return sum(max(0.,self.measure(b)-self.measure(a)) for a,b in merged(spans))/1e6


def progress_phase(phase,**facts):
    TraceProgress.update(phase=phase,**facts)
    if Journal['path'] is None:return
    if Journal['stream'] is None:Journal['stream']=Path(Journal['path']).open('x')
    row={'phase':phase,'elapsed_ns':int((time.monotonic()-Journal['started'])*1e9),**TraceProgress}
    raw=(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n').encode()
    require(len(raw)<=1024,'Bounded phase receipt')
    if Journal['records']>=COST['progress_records'] or Journal['bytes']+len(raw)>COST['progress_bytes']:
        TraceProgress['progress_capacity_reached']=True;return
    Journal['stream'].write(raw.decode());Journal['stream'].flush()
    Journal['records']+=1;Journal['bytes']+=len(raw)


def configure_deadline(output):
    Journal.update(path=str(output.with_suffix('.progress.jsonl')),started=time.monotonic())
    require(not Path(Journal['path']).exists(),'Append-only progress receipt')
    def deadline(signum,frame):raise TimeoutError('Soft280s deadline; attribution held')
    signal.signal(signal.SIGALRM,deadline);signal.alarm(COST['soft_deadline_seconds'])


def prepare_failure_export(phase='held_failure_export'):
    # An independent hard alarm leaves at least20s after the normal soft deadline.
    signal.signal(signal.SIGALRM,signal.SIG_DFL)
    remaining=COST['wall_seconds']-(time.monotonic()-Journal['started'])
    signal.alarm(max(1,int(math.ceil(remaining))))
    progress_phase(phase)


def indexed_parser_source(stream):
    original,seams=retained_parser_source(stream)
    changes=(
      ('busy=merged(compute+nccl+copies);idle=[];cursor=a',
       "category_indexes={name:CoverageIndex(spans) for name,spans in (('compute',compute),('nccl',nccl),('copy_memset',copies))}\n    busy=merged(list(category_indexes['compute'].union)+list(category_indexes['nccl'].union)+list(category_indexes['copy_memset'].union));idle=[];cursor=a"),
      ('groups=defaultdict(list);bythread=defaultdict(list)',
       "category_indexes['idle']=CoverageIndex(idle);progress_phase('category_unions_ready')\n    groups=defaultdict(list);bythread=defaultdict(list)"),
      ('overlap(clip(v),idle)',"category_indexes['idle'].overlap(clip(v))"),
      ('overlap(clip(v),compute)',"category_indexes['compute'].overlap(clip(v))"),
      ('overlap(clip(v),nccl)',"category_indexes['nccl'].overlap(clip(v))"),
      ('# Exact unique CUDA launch correlation',"progress_phase('group_interval_queries_complete')\n    # Exact unique CUDA launch correlation"),
      ('_details=dict(gpu=gpu,', '_details=dict(category_indexes=category_indexes,gpu=gpu,'))
    source=checked_changes(original,changes,'Indexed retained recover')
    return source,(*seams,*changes)


def progress_checked_trace(stream,expected_stat):
    base=retained_checked_trace(stream,expected_stat)
    class ProgressTrace(base):
        def __iter__(self):
            progress_phase('raw_stream_started');iterator=super().__iter__()
            try:
                for event in iterator:
                    current=TraceProgress['logical_raw_bytes']
                    if current-Journal['last_raw_bytes']>=16*2**20:
                        Journal['last_raw_bytes']=current;progress_phase('raw_stream_reading')
                    yield event
            finally:iterator.close()
            # The retained iterator has completed digest and both fd/path stat checks.
            require(self.sha256 is not None,'Raw EOF has retained digest')
            progress_phase('raw_EOF_digest_stat_complete',raw_EOF_completed=True,raw_sha256=self.sha256)
    return ProgressTrace


def checked_changes(original,changes,label):
    source=original
    for before,after in changes:
        require(source.count(before)==1,label+' unique seam: '+before)
        source=source.replace(before,after,1)
    inverse=source
    for before,after in reversed(changes):inverse=inverse.replace(after,before,1)
    require(inverse==original,label+' whole exact inverse');ast.parse(source);return source


def source_proof():
    """New interval semantics/scaling and deadline receipts only; no retained raw/main."""
    began=time.monotonic();assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,)*2);signal.alarm(90)
    base=HERE/'sft31_current_cached6_profile_retained_readout_resume_20261009_v1.py'
    text=base.read_text();tree=ast.parse(text);ns={}
    for n in tree.body:
        if isinstance(n,ast.FunctionDef) and n.name in ('merged','length','overlap'):
            exec(compile(ast.Module(body=[n],type_ignores=[]),str(base)+':original_interval_oracle','exec'),ns)
    globals()['merged']=ns['merged']
    cases=[('empty',[],[]),('disjoint',[(0,1),(3,4)],[(1,3)]),
      ('touching',[(0,1),(1,2)],[(1,3)]),('overlap',[(0,3),(2,5)],[(1,4)]),
      ('nested',[(0,10),(2,4)],[(3,5),(4,6)]),('zero',[(0,0),(1,1)],[(0,2)]),
      ('signed',[(-7,-2),(-3,1)], [(-9,-5),(-1,3)]),
      ('fractional',[(.125,.625),(.5,1.875)],[(.375,.875),(1.25,2.25)]),
      ('large_offset',[(1e12+.125,1e12+1.875)],[(1e12+.5,1e12+1.5)])]
    results=[]
    for name,left,right in cases:
        expected=ns['overlap'](left,right);actual=CoverageIndex(right).overlap(left)
        difference=abs(actual-expected);require(difference<=QUERY_ABSOLUTE_TOLERANCE_SECONDS,'Declared interval query tolerance')
        results.append(dict(case=name,original_seconds=expected,indexed_seconds=actual,absolute_difference_seconds=difference))
    mutable=[(0,1)];first=CoverageIndex(mutable);mutable.append((2,3));second=CoverageIndex(mutable)
    require(first.overlap([(2,3)])==0 and second.overlap([(2,3)])==1e-6,'No stale identity cache; explicit fresh construction')
    stream=old.load(old.STREAM,'P2P_indexed_source_only_stream');source,seams=parser_source(stream)
    nspace={'__file__':str(stream.OLD),'__name__':'source_only_indexed_recover','PRIVATE':PRIVATE,
      'FILL_CPU_NAMES':FILL_CPU_NAMES,'COST':COST,'CoverageIndex':CoverageIndex,'progress_phase':progress_phase}
    exec(compile(source,str(__file__)+':indexed_recover_proof','exec'),nspace)
    recover=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='recover')
    statement=next(n for n in ast.walk(recover) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='group_metrics' for t in n.targets))
    compute=[(float(i),float(i)+.75) for i in range(128)];groups={str(i):[(float(i),float(i)+.5)] for i in range(118)}
    counts={'full_compute_index_builds':0,'compute_query_calls':0};ci=CoverageIndex(compute);counts['full_compute_index_builds']+=1
    class CountQueries:
        def overlap(self,spans):counts['compute_query_calls']+=1;return ci.overlap(spans)
    nspace.update(groups=groups,clip=lambda spans:list(spans),category_indexes={'compute':CountQueries(),'nccl':CoverageIndex([]),'idle':CoverageIndex([])})
    result=eval(compile(ast.Expression(statement.value),str(__file__)+':actual_indexed_group_expression','eval'),nspace)
    require(len(result)==118 and counts=={'full_compute_index_builds':1,'compute_query_calls':118},'118-group indexed scaling counts')
    fn_source=ast.get_source_segment(_V2_LOADER_SOURCE,next(n for n in ast.parse(_V2_LOADER_SOURCE).body if isinstance(n,ast.FunctionDef) and n.name=='p2p_metrics'))
    require("details['category_indexes']['compute']" in fn_source and "overlap(spans,details['compute'])" not in fn_source,'P2P reads completed category index')
    fixture=next(n for n in ast.parse(_V2_LOADER_SOURCE).body if isinstance(n,ast.FunctionDef) and n.name=='retained_v1_source_proof')
    start=next(i for i,n in enumerate(fixture.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='annotations' for t in n.targets))
    end=next(i for i,n in enumerate(fixture.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='result' for t in n.targets))
    tiny={**globals()};exec(compile(ast.Module(body=fixture.body[start:end],type_ignores=[]),str(__file__)+':exact_P2P_fixture','exec'),tiny)
    tiny['d']['category_indexes']={'compute':CoverageIndex(tiny['d']['compute'])}
    p2p=p2p_metrics(tiny['row'],tiny['d'],nspace)
    require(abs(p2p['raw_issue_NCCL_overlap_with_any_compute_seconds']-2e-6)<=QUERY_ABSOLUTE_TOLERANCE_SECONDS,'Actual indexed P2P call agrees on fixture')
    tiny['d']['runtime'][7]=None;unknown=p2p_metrics(tiny['row'],tiny['d'],nspace)
    require(unknown['raw_issue_NCCL_residence_union_seconds']==0 and unknown['unknown_events'],'Actual ambiguous-runtime gate unchanged')
    tiny['d']['annotations']=tiny['d']['annotations'][1:];rejected=False
    try:p2p_metrics(tiny['row'],tiny['d'],nspace)
    except ValueError:rejected=True
    require(rejected,'Actual passive-count/source rejection unchanged')
    # Exact stream wrapper with a stand-in iterator: EOF is distinct from attribution.
    class FakeTrace:
        def __iter__(self):self.sha256='fixture_digest';yield {'ts':.5,'dur':.25,'args':{'id':2**63+7}}
    saved=globals()['retained_checked_trace'];globals()['retained_checked_trace']=lambda s,t:FakeTrace
    saved_progress=dict(TraceProgress)
    try:
        obj=progress_checked_trace(None,None)();events=list(obj)
        require(events[0]['args']['id']==2**63+7 and TraceProgress['raw_EOF_completed'] and not TraceProgress['completed'],
          'Arbitrary integer untouched; raw EOF separate from attribution')
    finally:globals()['retained_checked_trace']=saved;TraceProgress.clear();TraceProgress.update(saved_progress)
    # Signal fixture: invoke the installed real handler without waiting or writing a raw report.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='P2P_reader_source_fixture_') as tmp:
        configure_deadline(Path(tmp)/'result.json')
        caught=False
        try:signal.getsignal(signal.SIGALRM)(signal.SIGALRM,None)
        except TimeoutError:caught=True
        require(caught,'Soft deadline raises caught TimeoutError')
        prepare_failure_export();Journal['stream'].close();Journal['stream']=None
        receipt=json.loads(Path(Journal['path']).read_text())
        require(receipt['phase']=='held_failure_export' and Journal['bytes']<=COST['progress_bytes'],'Bounded held phase receipt')
        Journal.update(path=None,started=None);signal.alarm(0)
    require(COST['wall_seconds']-COST['soft_deadline_seconds']>=15,'Export margin inside total300s')
    output=HERE/'sft31-current-P2P-two-buffer-prefetch-resume-20261010-profile-trace-reader-proof-v2.json'
    require(not output.exists(),'Append-only new source proof')
    report=dict(source_only_passed=True,created_utc=datetime.now(timezone.utc).isoformat(),
      declared_absolute_query_tolerance_seconds=QUERY_ABSOLUTE_TOLERANCE_SECONDS,interval_cases=results,
      scaling=counts,original_118group_full_compute_merges=118,claim='Operation counts only; no actual runtime or speed claim.',
      exact_V1_loader_seams=len(V1_SEAMS),exact_effective_template_seams=len(TEMPLATE_SEAMS),exact_parser_seams=len(seams),
      actual_trace_reads=0,framework_imports=0,GPU_calls=0,frozen_main_calls=0,
      actual_read_completion=None,actual_attribution_completion=None,new_raw_cost_admission_required=True,
      actual_indexed_P2P_fixture_and_ambiguity_count_gates=True,
      wall_seconds=time.monotonic()-began,reader={'path':str(Path(__file__)),'bytes':Path(__file__).stat().st_size,'sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps(report));signal.alarm(0)


raw=V1.read_bytes()
if hashlib.sha256(raw).hexdigest()!=V1_SHA:raise ValueError('Frozen V1 parser')
original=raw.decode()
V1_SEAMS=(
 ('def source_proof():','def retained_v1_source_proof():'),
 ('rows=[]\n    for name,fields',"compute_index=details['category_indexes']['compute'];layer_indexes={layer:CoverageIndex(spans) for layer,spans in layer_compute.items()}\n    rows=[]\n    for name,fields"),
 ("overlap(spans,details['compute'])",'compute_index.overlap(spans)'),
 ("overlap(spans,layer_compute[current_layer])",'layer_indexes[current_layer].overlap(spans)'),
 ("overlap(spans,layer_compute[fields['target_layer']])","layer_indexes[fields['target_layer']].overlap(spans)"),
 ("overlap(all_issue,details['compute'])",'compute_index.overlap(all_issue)'),
 ("exec(compile(source,str(__file__)+':exact_P2P_successor','exec'),globals())",'_V1_EFFECTIVE_SOURCE=source'))
_source=original
for before,after in V1_SEAMS:
    if _source.count(before)!=1:raise ValueError('Unique V1 loader seam: '+before)
    _source=_source.replace(before,after,1)
_inverse=_source
for before,after in reversed(V1_SEAMS):_inverse=_inverse.replace(after,before,1)
if _inverse!=original:raise ValueError('Whole V1 loader inverse')
_V2_LOADER_SOURCE=_source
exec(compile(_source,str(__file__)+':checked_V1_loader','exec'),globals())
TEMPLATE_SEAMS=(
 ('def parser_source(stream):','def retained_parser_source(stream):'),
 ('def checked_trace(stream,expected_stat):','def retained_checked_trace(stream,expected_stat):'),
 ('"FILL_CPU_NAMES":FILL_CPU_NAMES,"COST":COST}',
  '"FILL_CPU_NAMES":FILL_CPU_NAMES,"COST":COST,"CoverageIndex":CoverageIndex,"progress_phase":progress_phase}'),
 ('row=namespace["recover"](2,1);TraceProgress["completed"]=True',
  'row=namespace["recover"](2,1);progress_phase("recover_complete")'),
 ('d=row["_details"];row["fill_kernel_diagnostics"]=',
  'progress_phase("fill_attribution");d=row["_details"];row["fill_kernel_diagnostics"]='),
 ('row["P2P_prefetch_diagnostics"]=p2p_metrics(row,d,namespace)',
  'progress_phase("P2P_attribution");row["P2P_prefetch_diagnostics"]=p2p_metrics(row,d,namespace)'),
 ('row=classify(row,namespace)','progress_phase("source_attribution");row=classify(row,namespace)'),
 ('    return row\n\n\ndef main():',
  '    TraceProgress["completed"]=True;progress_phase("attribution_complete")\n    return row\n\n\ndef main():'),
 ('signal.alarm(COST["wall_seconds"])','configure_deadline(args.output)'),
 ('began=time.monotonic();metadata=Metadata();review,_=metadata.get(args.root_review)\n    metadata.get(__file__,review["reader"])\n    for name,digest in review["source_sha256"].items():require(metadata.get(name)[1]["sha256"]==digest,"Frozen parserdependency")\n    try:row=read_actual(review,metadata)',
  'began=time.monotonic();metadata=Metadata()\n    try:\n        review,_=metadata.get(args.root_review)\n        metadata.get(__file__,review["reader"])\n        for name,digest in review["source_sha256"].items():require(metadata.get(name)[1]["sha256"]==digest,"Frozen parserdependency")\n        row=read_actual(review,metadata)\n        prepare_failure_export("report_export_started")'),
 ('except (ValueError,KeyError,FileNotFoundError,MemoryError) as error:',
  'except (ValueError,KeyError,FileNotFoundError,MemoryError,TimeoutError) as error:\n        prepare_failure_export()'),
 ('raw_trace_logical_bytes=TraceProgress["logical_raw_bytes"],trace_passes_started=',
  'raw_EOF_completed=TraceProgress.get("raw_EOF_completed",False),attribution_completed=TraceProgress["completed"],progress_path=Journal["path"],progress_bytes_before_report_export=Journal["bytes"],raw_trace_logical_bytes=TraceProgress["logical_raw_bytes"],trace_passes_started='),
 ('print(json.dumps({"status":row["status"]',
  'progress_phase("report_exported");Journal["stream"].close();Journal["stream"]=None\n    print(json.dumps({"status":row["status"]'),
 ('binding=review["actual_binding"];job=',
  'decision,_=metadata.get(review["new_raw_cost_decision"]["path"],review["new_raw_cost_decision"])\n    require(decision["authorize_corrected_raw_pass"] is True and decision["previous_timeout"]==PRIOR_TIMEOUT and decision["cost"]==COST,"Distinct root second-pass cost decision")\n    progress_phase("root_bound_preflight")\n    binding=review["actual_binding"];job='),
 ('if __name__=="__main__":','initialize_indexes_and_cost()\n\nif __name__=="__main__":'))
_V2_EFFECTIVE_SOURCE=checked_changes(_V1_EFFECTIVE_SOURCE,TEMPLATE_SEAMS,'Effective V1 template successor')
# Bind replacement factories before the retained main can execute.
parser_source=indexed_parser_source;checked_trace=progress_checked_trace
exec(compile(_V2_EFFECTIVE_SOURCE,str(__file__)+':indexed_P2P_effective','exec'),globals())
