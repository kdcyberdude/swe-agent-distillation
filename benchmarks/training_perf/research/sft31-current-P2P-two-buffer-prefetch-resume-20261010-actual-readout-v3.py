"""AP432/MF433 correction only; retained failed V1/V2, no archive rescan."""
import ast
import importlib.util
from pathlib import Path

H=Path(__file__).resolve().parent
PREFIX="sft31-current-P2P-two-buffer-prefetch-resume-20261010-"
V2=H/(PREFIX+"actual-readout-v2.py")
spec=importlib.util.spec_from_file_location("retained_prefetch_actual_reader_V2",V2)
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
source=V2.read_text()
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="reuse_source_phase")
function=ast.get_source_segment(source,node)
function=prior.original_replace(function,[
    ('len(manifest["source_sha256"])==432','len(manifest["source_sha256"])==433 and len(plan["source_sha256"])==432'),
    ('source_count=432','source_count=433')])
exec(compile(function,__file__+":AP432_MF433_only","exec"),prior.__dict__)
bound_source=prior.base.V1.read_text() if hasattr(prior.base,"V1") else prior.V1.read_text()
node=next(n for n in ast.parse(bound_source).body if isinstance(n,ast.FunctionDef) and n.name=="main")
main=ast.get_source_segment(bound_source,node)
main=prior.original_replace(main,[('actual-readout-v1.json','actual-readout-v3.json'),('finite-readout-v1.json','finite-readout-v3.json')])
namespace={**vars(prior.base),"__file__":str(Path(__file__).resolve()),"bind_runtime":prior.bind}
exec(compile(main,__file__+":same_single_finite_pass_main","exec"),namespace)

if __name__=="__main__":namespace["main"]()
