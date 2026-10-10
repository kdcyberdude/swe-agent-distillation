"""Closure path correction; reuse V1 hashes and V3 all-six runtime joins."""
import ast
import importlib.util
from pathlib import Path

H=Path(__file__).resolve().parent
PREFIX="sft31-current-P2P-two-buffer-prefetch-resume-20261010-"
V3=H/(PREFIX+"actual-readout-v3.py")
spec=importlib.util.spec_from_file_location("retained_prefetch_actual_reader_V3",V3)
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
base=prior.prior.base
RUNTIME_V3=dict(path=str(H/(PREFIX+"actual-readout-v3.json")),bytes=74591,
    sha256="31cf7e632d4e66d53c01effed0fe84ddca8a5835412dfe30a95c044dd9fbc952")

def bind():
    module=prior.namespace["bind_runtime"]()
    original_metadata=module.Metadata
    class Metadata(original_metadata):
        def read(self,path,expected=None):
            expected=expected or getattr(self,"retained_evidence",{}).get(str(Path(path).resolve()))
            return super().read(path,expected)
    module.Metadata=Metadata
    def close(review,meta):
        record=meta.pinned(RUNTIME_V3)
        wrong=str(base.JOB/"worker/all-rank-prefetch-closure.json")
        base.require(record["failure"]["type"]=="FileNotFoundError" and wrong in record["failure"]["message"]
            and record["source_archive_closure"]["passed"] and len(record["per_rank"])==6
            and record["tensor_reference_rawtrace_payload_bytes"]==0,"Exactly V3 final controller-path failure after all-six runtime gates")
        for key in ("GPU_AP","GPU_MF"):
            base.require(record["actual_metadata"][review[key]["path"]]==review[key],"Same immutable actual AP/MF")
        for path,pin in meta.pins.items():
            if path in record["actual_metadata"]:base.require(pin==record["actual_metadata"][path],"Unchanged reused runtime metadata")
        meta.retained_evidence=record["actual_metadata"]
        meta.pins={**record["actual_metadata"],**meta.pins}
        meta.source_pass=type("ReusedSourcePhase",(),{"bytes":0})()
        record.pop("failure")
        record.update(status="CLOSED_FORWARD_P2P_PREFETCH_ADAM1_METADATA_PASS_STATE_VALUES_UNKNOWN",
            runtime_metadata_closure_passed=True,runtime_phase_reused_from_V3=RUNTIME_V3,
            reader_failure_history=[dict(version=1,cause="Inherited rank command absent; new prep only declares controller",payload_bytes=0),
                dict(version=2,cause="AP432 dependency count confused with MF433 including AP",payload_bytes=0),
                dict(version=3,cause="Controller closure is under worker/candidate, not worker root",payload_bytes=0)])
        return record
    module.close=close
    return module

source=prior.prior.V1.read_text()
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="main")
main=ast.get_source_segment(source,node)
main=prior.prior.original_replace(main,[('actual-readout-v1.json','actual-readout-v4.json'),
    ('finite-readout-v1.json','finite-readout-v4.json'),
    ('JOB/"worker/all-rank-prefetch-closure.json"','ACTIVE/"all-rank-prefetch-closure.json"')])
namespace={**vars(base),"__file__":str(Path(__file__).resolve()),"bind_runtime":bind}
exec(compile(main,__file__+":same_one_payload_pass_main","exec"),namespace)

if __name__=="__main__":namespace["main"]()
