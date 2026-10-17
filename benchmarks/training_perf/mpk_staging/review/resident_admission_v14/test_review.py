"""Synthetic CPU protocol fixtures against actual reviewed functions; no GPU evidence."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

BASE=Path(__file__).resolve().parents[2]
SOURCE=BASE/'e2b/resident_admission_v14/admission.py'
spec=importlib.util.spec_from_file_location('reviewed_resident_admission',SOURCE)
admission=importlib.util.module_from_spec(spec);spec.loader.exec_module(admission)

class Review(unittest.TestCase):
    def test_failed_unrelated_parent_currently_passes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            def save(name,row):
                p=root/name;p.write_text(json.dumps(row));return str(p)
            receipt=save('receipt.json',{'finished_utc':'synthetic','label':'unrelated-failed-job','exit_code':1,'timed_out':True})
            keys=('fresh_native335','per_operation_numerical','full35_layer_graph','numerical_chain_trace','full35_layer_first_step_trace','natural_generation')
            passed={'short_model_milestone_passed':True,'checks':{k:{'passed':True} for k in keys},'receipt':{'label':'other-successful-job','exit_code':0,'timed_out':False}}
            audit=save('audit.json',passed)
            resources=save('resources.json',{'completed':True,'results':[{'arch':120,'configuration':'W96/S4/remote0/CUTLASSTrue/B1/32K/resident/profileFalse','CPU_resource_bounds_passed':True,'functions':{'worker':{'total_shared_bytes':100}},'per_block_shared_limit_bytes':200,'all_reported_function_spill_bytes_zero':True,'source_sha256':{}}]})
            binary=root/'nsys';binary.write_bytes(b'synthetic CPU fixture')
            nsys=save('nsys.json',{'passed':True,'image_id':'fixture','binary':str(binary),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'cudaProfilerApi_capture_supported':True,'sqlite_export_supported':True,'profile_argv_validated':True,'tool_files_sha256':{}})
            args={'onepass_queue_receipt':receipt,'onepass_closed_audit':audit,'onepass_closed_audit_sha256':hashlib.sha256(Path(audit).read_bytes()).hexdigest(),'resident_resource_audit':resources,'nsys_preflight_receipt':nsys,'image_id':'fixture','nsys_binary':str(binary)}
            self.assertEqual(admission.require_closed_onepass(args),passed)

    def test_reviewed_sources_parse_without_gpu_import(self):
        import ast,sys
        for relative in ['e2b/resident_admission_v14/resident_factory.py','e2b/resident_admission_v14/runner.py','e2b/resident_boundary_v12/boundary.py','e2b/resident_boundary_v12/model_decode.py','coordinator_runtime_v1/resident_lifetime_v15/trace_audit.py']:
            ast.parse((BASE/relative).read_text())
        self.assertNotIn('torch',sys.modules)
        self.assertNotIn('mirage',sys.modules)

if __name__=='__main__':unittest.main()
