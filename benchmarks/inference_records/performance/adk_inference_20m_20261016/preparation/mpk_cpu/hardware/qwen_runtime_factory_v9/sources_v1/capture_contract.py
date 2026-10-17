"""CPU native-capture/readiness gate; no Torch/CUDA imports or observers run."""
from pathlib import Path
import hashlib,json
POLICY={'max_model_len':32768,'reasoning_effort':'xhigh','MTP_method':'mtp','MTP_k':4,'model_precision':'original_fp8','recurrent_state_dtype':'torch.float32','kv_dtype':'torch.bfloat16','engine_seed':42,'TP':1,'PP':6,'APC':False,'enforce_eager':True,'natural_cases':[42,43]}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def validate_capture_gate(spec):
 path=spec.get('native_capture_gate_path')
 if not path:raise ValueError('Actual post-convolution trained-MTP5 capture/closed-native control gate is missing; no device imports allowed')
 if spec['source_sha256'].get(path)!=sha(path):raise ValueError('Actual native capture gate must be immutable/source pinned')
 gate=load(path)
 if gate.get('completed') is not True or gate.get('policy')!=POLICY:raise ValueError('Original xhigh/MTP4/FP32state/BF16KV policy not verified')
 if gate.get('native_unarmed_armed_after_controls_identical') is not True or gate.get('native_parent_closed') is not True:raise ValueError('Closed original native controls before/armed/after required')
 if gate.get('image_id')!=spec.get('image_id') or gate.get('original_public_requests_sampling_templates_and_stopping_reused') is not True:raise ValueError('Pinned native image and unchanged original request/sampling/template/stopping controls required')
 control_path=gate.get('control_input_contract_path')
 if not control_path or spec['source_sha256'].get(control_path)!=gate['source_sha256'].get(control_path) or sha(control_path)!=gate['source_sha256'][control_path]:raise ValueError('Original native request/control input contract must be pinned')
 if gate.get('observer_version')!='corrected-rank3-v8':raise ValueError('Actual rank3 post-conv observer required; preconv/prefill forbidden')
 report_path=gate['report_path'];payload_path=gate['payload_path']
 for p in (report_path,payload_path):
  if spec['source_sha256'].get(p)!=gate['source_sha256'].get(p) or sha(p)!=gate['source_sha256'][p]:raise ValueError('Actual captured state/input bytes differ')
 report=load(report_path)
 if report.get('native_operation_completed') is not True or report.get('validated_tensor_metadata') is not True:raise ValueError('Actual completed native operation capture absent')
 if report['file_sha256']!=sha(payload_path):raise ValueError('Native capture report/payload SHA mismatch')
 if report.get('model_dtype')!='torch.bfloat16' or report.get('quantization')!='fp8':raise ValueError('Original FP8 weight/native BF16 compute model contract changed')
 metadata=report['metadata']
 for name,shape,dtype in [('mixed_qkv',[5,10240],'torch.bfloat16'),('a',[5,48],'torch.bfloat16'),('b',[5,48],'torch.bfloat16'),('output_gate',[5,48,128],'torch.bfloat16'),('native_output',[5,48,128],'torch.bfloat16'),('A_log',[48],'torch.float32'),('dt_bias',[48],'torch.bfloat16'),('norm_weight',[128],'torch.bfloat16')]:
  if metadata[name]['shape']!=shape or metadata[name]['dtype']!=dtype:raise ValueError('Captured original rank/dtype differs: '+name)
 plan=report['plan'];slots=plan['compact_state_slots'];count=plan['native_accepted_count'];capacity=plan['compact_slot_count']
 if len(slots)!=5 or not 1<=count<=5 or not 2<=capacity<=6 or any(type(i)is not int or not 1<=i<capacity for i in slots) or plan['compact_source_slot']!=slots[count-1]:raise ValueError('Original native accepted-count/slot mapping changed')
 if capacity!=6:raise ValueError('Native valid duplicate-slot capacity requires a matched new CPU worker variant; selected v10 graph is StateS6')
 for name in ('before_state','after_state'):
  if metadata[name]['shape']!=[capacity-1,48,128,128] or metadata[name]['dtype']!='torch.float32':raise ValueError('Original FP32 temporal state changed')
 if report['gate_activation']!='silu' or report['scale']!=128**-.5 or report['norm_eps']!=1.e-6:raise ValueError('Native GDN scale/gate/epsilon changed')
 if not report.get('original_strides') or not report.get('tensor_sha256'):raise ValueError('Actual native stride/byte provenance absent')
 return gate,report
