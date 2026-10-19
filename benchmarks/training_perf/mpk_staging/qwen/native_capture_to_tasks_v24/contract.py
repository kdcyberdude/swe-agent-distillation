"""Immutable successful native-capture/closed-audit gate, before device imports."""
from pathlib import Path
import hashlib,json
EXPECTED_CAPTURE_SHA='3966a13acbec71652d6d5e82f304f0ac89877919ea64fd0f00d702c583350914'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def need(value,message):
 if not value:raise ValueError(message)
def pinned(spec,path):
 need(spec['source_sha256'].get(str(path))==sha(path),'Unpinned/changed capture proof: '+str(path));return load(path)
def success(receipt,label):
 need(receipt.get('finished_utc') and type(receipt.get('exit_code'))is int and receipt['exit_code']==0 and receipt.get('timed_out') is False and receipt.get('label')==label,'Exact successful terminal parent required')
def arg(command,option,value):
 need(command.count(option)==1 and command.index(option)+1<len(command) and command[command.index(option)+1]==value,'Exact command binding required: '+option)
def validate_capture_gate(spec):
 gate=spec.get('native_capture_v24')
 need(isinstance(gate,dict),'Real SUCCESSFUL V22 + independent closedV20 evidence is missing; no device import')
 receipt=pinned(spec,gate['parent_receipt']);success(receipt,gate['parent_label'])
 need(gate['capture_spec_sha256']==EXPECTED_CAPTURE_SHA,'Only exact reviewed V22 capture supported')
 parent=pinned(spec,gate['capture_spec']);need(sha(gate['capture_spec'])==EXPECTED_CAPTURE_SHA and parent['queue_label']==receipt['label'],'Parent/capture spec mismatch')
 for option,value in [('--spec',gate['capture_spec']),('--spec-sha256',EXPECTED_CAPTURE_SHA)]:arg(receipt['command'],option,value)
 for path,digest in parent['source_sha256'].items():need(sha(path)==digest and spec['source_sha256'].get(path)==digest,'Parent capture source map/bytes differ')
 closed=pinned(spec,gate['audit_receipt']);success(closed,gate['audit_label'])
 for option,value in [('--receipt',gate['parent_receipt']),('--spec',gate['capture_spec']),('--spec-sha256',EXPECTED_CAPTURE_SHA),('--output',gate['audit_path'])]:arg(closed['command'],option,value)
 need(any(path.endswith('/native_capture_closed_audit_v20/adapter.py') and path in spec['source_sha256'] for path in closed['command']),'Pinned independent closed adapter required')
 for name,digest in {'adapter.py': '3c04fe596a30dd9ce93112c2d252cc9a9552064c54649c61109cac3bec00cf91', 'audit.py': '3ba4f7d729775faceaf1bd3dadb88bf9b7c53ebfb10fa1c1f9450621b28a11e1', 'torch_zip.py': 'fe17db7dcdef44cf4164b819830e755aa2a2ed11f69ddeca7bf138a8ff10f083'}.items():
  path=str(Path(gate['torch_zip_reader']).parent/name)
  need(spec['source_sha256'].get(path)==digest==sha(path),'Exact independent closed auditor source changed')
 report=pinned(spec,gate['audit_path']);need(report.get('passed') is True and report.get('qualified') is False and report.get('native_responses')==36 and report.get('candidate_operations_executed') is False,'Actual independent native-only closed audit did not pass')
 for path in (gate['capture_spec'],gate['parent_receipt']):need(report['evidence_sha256'].get(path)==sha(path),'Audit does not bind actual raw parent/spec bytes')
 need(report.get('GDN_FP8_same_invocation_claimed') is False and report.get('current_verification_acceptance_or_conv_rollback_proven') is False,'Independent controls cannot establish model/MTP verification')
 # Closed CPU evidence and actual native artifacts are individually pinned again
 # into the FUTURE operation candidate; an old successful JSON alone is insufficient.
 root=Path(parent['run_root'])/'generation';files=['completion.json','outputs.jsonl','native_identity.json','capture_reports.json']+[f'mtp_raw_{phase}_{seed}.json' for phase in ('unarmed','armed','after') for seed in (42,43)]
 for name in files:pinned(spec,root/name) if name.endswith('.json') else need(spec['source_sha256'].get(str(root/name))==sha(root/name),'Original native outputs changed')
 reports=load(root/'capture_reports.json');need(len(reports)==6,'Actual six-rank reports required')
 selected={}
 for kind in ('gdn','fp8'):
  rows=[row[kind] for row in reports if not row[kind].get('skipped')];need(len(rows)==1,'Missing/duplicate real '+kind+' variant')
  path=Path(rows[0]['report']);need(path.resolve().is_relative_to((root/'snapshots').resolve()),'Capture report escapes native run')
  source=pinned(spec,path);payload=path.parent/source['file']
  need(spec['source_sha256'].get(str(payload))==sha(payload)==source['file_sha256'],'Actual serialized native payload changed')
  need(report['evidence_sha256'].get(str(path))==sha(path),'Closed audit does not bind selected native report')
  selected[kind]={'report':source,'path':str(path),'payload':str(payload)}
 reference=Path(selected['fp8']['path']).parent/'native_FP64_reference.pt'
 need(spec['source_sha256'].get(str(reference))==sha(reference),'Actual native represented-FP64 reference must be pinned')
 return parent,selected
