"""Freeze new native-only capture sources/spec; never run admission or inference."""
import hashlib,json,shutil,importlib.util,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ART=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
OLD=ART/'qwen_native_capture_candidate_v14';NEW=ART/'qwen_native_capture_candidate_v22';OLD_SHA='45f2eb4e7ecbdc9d2227909efd8cae849b730ea287daaf1658927de1d67ec550'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,r):p.write_text(json.dumps(r,indent=2)+'\n')
def prepare():
 if sha(OLD/'spec.json')!=OLD_SHA:raise ValueError('Sealed original V14 spec changed')
 old=json.loads((OLD/'spec.json').read_text())
 for name,digest in old['source_sha256'].items():
  if sha(name)!=digest:raise ValueError('Sealed V14 source/input changed')
 if NEW.exists():raise ValueError('Never replace candidate')
 shutil.copytree(OLD,NEW)
 for name in ('mtp_work.py','mtp_metrics.py'):shutil.copyfile(HERE/name,NEW/name)
 p=NEW/'controller.py';s=p.read_text();start=s.index('def mtp_delta(');end=s.index('\ndef command(',start)
 s=s[:start]+"def mtp_delta(before,after):\n from mtp_metrics import validate_snapshots\n return validate_snapshots(before,after)\n"+s[end:]
 s=s.replace("references=json.loads(Path(s['reference_path']).read_text());llm=", "references=None;llm=")
 marker="     after=[asdict(m) for m in llm.get_metrics()]"
 if s.count(marker)!=1:raise ValueError('Actual generation metric boundary changed')
 s=s.replace(marker,marker+"\n     write(out/('mtp_raw_'+phase+'_'+str(seed)+'.json'),{'schema':'native-mtp-snapshot/v1','phase':phase,'seed':seed,'before':before,'after':after})\n     if references is None:references=json.loads(Path(s['reference_path']).read_text())")
 s=s.replace("'mtp':mtp_delta(before,after)","'mtp':mtp_delta(before,after),'raw_metrics_file':'mtp_raw_'+phase+'_'+str(seed)+'.json'")
 s=s.replace("'completed':True,'native_controls_exact'", "'completed':True,'raw_mtp_schema':'native-mtp-snapshot/v1','native_controls_exact'")
 p.write_text(s)
 def move(x):
  if isinstance(x,str):return x.replace(str(OLD),str(NEW)).replace('native_postconv_capture_v14','native_postconv_capture_v22').replace('20261017-v14','20261017-v22').replace('qwen-native-mtp5-v14','qwen-native-mtp5-v22')
  if isinstance(x,list):return [move(v) for v in x]
  if isinstance(x,dict):return {move(k):move(v) for k,v in x.items()}
  return x
 spec=move(old)
 for name in list(spec['source_sha256']):spec['source_sha256'][name]=sha(name)
 for name in ('mtp_metrics.py','mtp_work.py'):spec['source_sha256'][str(NEW/name)]=sha(NEW/name)
 write(NEW/'spec.json',spec)
 info=importlib.util.spec_from_file_location('native_capture_v22_controller',NEW/'controller.py');mod=importlib.util.module_from_spec(info);info.loader.exec_module(mod);mod.read_spec(NEW/'spec.json',sha(NEW/'spec.json'))
 write(NEW/'unadmitted_command_v22.json',{'GPU_admitted':False,'GPU_executed':False,'command':mod.command(spec,NEW/'spec.json',sha(NEW/'spec.json'))})
 return spec
if __name__=='__main__':prepare()
