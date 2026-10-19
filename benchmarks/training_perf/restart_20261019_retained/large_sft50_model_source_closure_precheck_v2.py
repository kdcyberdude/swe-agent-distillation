import ast,hashlib,json,subprocess,sys
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015'
sys.path.insert(0,str(R));sys.path.insert(0,str(H))
from benchmarks.training_perf import large_sft_fresh_model as worker,large_sft_fresh_model_readout as auditor
def sha(p):
    with Path(p).open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
paths={Path(worker.__file__),Path(auditor.__file__)}
for module in tuple(sys.modules.values()):
    name=getattr(module,'__file__',None)
    if name:
        p=Path(name).absolute()
        if p.is_file() and p.suffix=='.py' and p.is_relative_to(R) and not p.is_relative_to(R/'benchmarks/.venv'):paths.add(p)
source=Path('/tmp/large_sft50_prepare_fresh_model_v3.py').read_text()
start=source.index('tracked=[R/p ');stop=source.index("decision='Userauthorizedfreshrestart",start)
exec(compile(source[start:stop],'/tmp/large_sft50_prepare_fresh_model_v3.py:actual_closure_precheck','exec'),globals())
required=['baseline32k-large-unused-kv-v1.py','pm_sft_pcie_nvml_v1.py','grpo-fullcycle-root-default-20261011-controller-lease-v1.py',
    'sft31_w4_input_vjp_v1.py','sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py','grpo-fullcycle-large-default-20261011-fullmodel-v1.py']
assert all(str(H/'research'/name) in sources for name in required)
tracked_set={str(R/p) for p in subprocess.check_output(['git','ls-files'],cwd=R,text=True).splitlines()}
ignored={p:digest for p,digest in sources.items() if p.startswith(str(H/'research')) and p not in tracked_set}
d=dict(schema='large_sft_actual_preparer_source_closure_CPU_check_v1',passed=True,preparer_sha256=sha('/tmp/large_sft50_prepare_fresh_model_v3.py'),
    used_actual_preparer_body=True,required_legacy_sources=required,referenced_ignored_research_sources=ignored,source_count=len(sources),
    scope='CPU execution of actual preparer import/literal source traversal before its dependency-gated enqueue. No GPU calls, model launch or runtime import-completeness claim.')
with (A/'fresh_model_source_closure_CPU_v2.json').open('x') as file:file.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(passed=True,source_count=len(sources),referenced_ignored_research_sources=len(ignored))))
