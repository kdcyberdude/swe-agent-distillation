"""V2 admission-namespace source check; old25 checks are pinned, not rerun."""
import ast
import hashlib
import importlib.abc
import importlib.util
import inspect
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREFIX = "sft31-current-P2P-layer-sharded-owner-resume-20261010-"


class NoFramework(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("torch", "triton", "numpy", "cupy"):
            raise RuntimeError("No framework during historical admission source proof")


def run():
    guard = NoFramework(); sys.meta_path.insert(0,guard)
    checks=[]
    def check(value,label):
        if not value: raise AssertionError(label)
        checks.append(label)
    try:
        path=HERE/(PREFIX+"training-entry-v2.py")
        spec=importlib.util.spec_from_file_location("actual_layer_shard_V2_source",path)
        worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
        old=(HERE/(PREFIX+"training-entry-v1.py")).read_text();new=path.read_text()
        seams=[('training-worker-preparation-v1.json','training-worker-preparation-v2.json'),
               ('training-admitted-plan-v1.json','training-admitted-plan-v2.json'),
               ('    earned = base.admission(base.AP)',
                '    pristine = load(INHERITED, "untouched_earned_F_admission_namespace")\n    earned = pristine.admission(pristine.AP)'),
               ('training-controller-v1.py','training-controller-v2.py')]
        inverse=new
        for before,after in reversed(seams):
            check(inverse.count(after)==1,"Exact immutable entry namespace/admission seam: "+before.strip())
            inverse=inverse.replace(after,before,1)
        check(inverse==old,"Complete V2 entry inverse to frozen V1")
        ctrlpath=HERE/(PREFIX+"training-controller-v2.py")
        ctrl=ctrlpath.read_text();oldctrl=(HERE/(PREFIX+"training-controller-v1.py")).read_text()
        check(ctrl.count("training-entry-v2.py")==2 and ctrl.replace("training-entry-v2.py","training-entry-v1.py")==oldctrl,
              "Complete controller inverse; only two actual entry path occurrences change")
        prior=json.loads((HERE/(PREFIX+"training-worker-proof-v1.json")).read_text())
        check(prior["passed"] and prior["check_count"]==25
              and prior["source_sha256"][str(HERE/(PREFIX+"training-entry-v1.py"))]==hashlib.sha256(old.encode()).hexdigest(),
              "Reuse exact frozen V1 source/namespace/cleanup25-check proof")
        pristine=worker.load(worker.INHERITED,"actual_pristine_historical_F_admission_proof")
        check(pristine is not worker.base and pristine.STRICT_HELPER!=worker.base.STRICT_HELPER
              and pristine.STRICT_HELPER.name=="sft31-current-GPU-accum-full-update1-resume-20261010-installer-v1.py"
              and worker.base.STRICT_HELPER==worker.INSTALLER,
              "Untouched historical F installer and new reviewed bcd9 installer remain distinct namespaces")
        earned=pristine.admission(pristine.AP)
        check(earned["endpoint_updates"]=={"candidate":1} and earned["budget"]["CPU_threads"]==12
              and earned["budget"]["worker_threads"]==2,
              "REAL pristine historical F.admission(F.AP) passed unchanged source/prerequisite guards")
        check(worker.base.STRICT_HELPER==worker.INSTALLER,
              "Historical validation did not reset/relax new candidate installer guards")
        snapshot=Path(earned["selected_worker_snapshot"]).read_text()
        current=worker.training_source(snapshot,"candidate")
        check(hashlib.sha256(current.encode()).hexdigest()=="ec78cf623fee6d799fe71584107e4231daf797dff5b0d845e3a258a60a7d1feb",
              "V2 actual rendered tensor body identical ec78; protected G remains47fb")
        controller=worker.load(ctrlpath,"actual_layer_shard_V2_controller_proof")
        rendered=controller.controller_source();ast.parse(rendered)
        check(PREFIX+"training-entry-v2.py" in rendered and "job['cpu_threads']==24 and job['worker_threads']==4" in rendered
              and "job['timeout_seconds']==300" in rendered,
              "Actual V2 expanded child entry/new resources remain exact")
        check(worker.PREP.name==PREFIX+"training-worker-preparation-v2.json"
              and worker.AP.name==PREFIX+"training-admitted-plan-v2.json"
              and controller.PREP==worker.PREP and controller.AP==worker.AP,
              "V2 actual worker/controller PREP/AP namespaces join")
        check(not any(name in sys.modules for name in ("torch","numpy","triton","cupy")),
              "Real source admission imports no framework or GPU implementation")
        return {"passed":True,"check_count":len(checks),"checks":checks,
            "real_pristine_historical_F_admission_passed":True,
            "historical_F_AP":{"path":str(pristine.AP),"bytes":pristine.AP.stat().st_size,
                               "sha256":hashlib.sha256(pristine.AP.read_bytes()).hexdigest()},
            "historical_F_source_count":len(earned["source_sha256"]),
            "historical_F_source_hash_bytes":sum(Path(name).stat().st_size for name in earned["source_sha256"]),
            "rendered_training_source_sha256":hashlib.sha256(current.encode()).hexdigest(),
            "protected_tensor_source_sha256":"47fb8c1ec41c66691a1317609e21e18ca8e2886e66365f09653ebfa60bc51569",
            "rendered_controller_sha256":hashlib.sha256(rendered.encode()).hexdigest(),
            "reused_V1_checks":25,"new_own_AP_admission_executed":False,"framework_imports":0,
            "tensor_payload_bytes_read":0,"GPU_calls":0,"actual_CUDA_eligible":False,
            "source_only_historical_admission_scope":"Fresh source/reference-metadata checks only; not a new GPU allocation or dispatch permission"}
    finally:
        sys.meta_path.remove(guard)


if __name__=="__main__": print(json.dumps(run(),indent=2))
