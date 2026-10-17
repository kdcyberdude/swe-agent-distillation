"""Reuse closed original native335-token control; no model/grade execution."""
from pathlib import Path
import json,hashlib
ROOT=Path(__file__).resolve().parents[4]
PRE=ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
AUDIT=PRE/'e2b_offline_batch85_closed_audit_v1.json'
EXPECTED_AUDIT='087d3957d62393b7ce29f3219e8bc2db46b8b85a39b324087d59a7717540855e'

def main():
 assert hashlib.sha256(AUDIT.read_bytes()).hexdigest()==EXPECTED_AUDIT
 audit=json.loads(AUDIT.read_text());assert audit['completed'] and audit['case85_by_phase']['serial_first']['tokens']==335
 path=next(Path(p) for p in audit['source_sha256'] if p.endswith('/generation/outputs.jsonl'))
 assert hashlib.sha256(path.read_bytes()).hexdigest()==audit['source_sha256'][str(path)]
 rows=[json.loads(line) for line in path.read_text().splitlines()]
 target=[row for row in rows if row['dataset']=='gsm8k' and row['index']==85 and row['phase']=='serial_first'];assert len(target)==1
 row=target[0];assert len(row['token_ids'])==335 and row['finish_reason']=='stop'
 output=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/e2b_mpk_screen_preparation_v2');output.mkdir(parents=True,exist_ok=False)
 reference={key:row[key] for key in ('dataset','index','phase','token_ids','text','finish_reason')};reference['historical_stop_reason_recorded']=False
 reference['source_outputs_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();reference['source_audit_sha256']=EXPECTED_AUDIT
 (output/'reference335.json').write_text(json.dumps(reference,indent=2)+'\n')
 record={'reference_path':str(output/'reference335.json'),'reference_sha256':hashlib.sha256((output/'reference335.json').read_bytes()).hexdigest(),'source':str(path),'source_audit':str(AUDIT),'source_audit_sha256':EXPECTED_AUDIT,'scope':'CPU reuse of existing native response; control comparator only, never inference prompt'}
 (PRE/'mpk_cpu/e2b_admission_v1/reference_reuse_v1.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
if __name__=='__main__':main()
