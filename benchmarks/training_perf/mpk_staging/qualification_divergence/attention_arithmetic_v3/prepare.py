"""Minimal missing BF16 probability-cast patch; never edit stage or prior candidates."""
import difflib,hashlib,json
from pathlib import Path
HERE=Path(__file__).parent
SOURCE=Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v3/source/include/mirage/persistent_kernel/tasks/gemma4/gemma4_attention.cuh')
SHA='519dcd7f49d09cd9f7d7b31a261d711a7e0489395b526febc85f412ed8b9b6d8'
OLD='accumulator[j]+=probability*float(v[(t*NK+kv_head)*D+d]);'
NEW='accumulator[j]+=float(type::bfloat16_t(probability))*float(v[(t*NK+kv_head)*D+d]);'
def main():
    raw=SOURCE.read_bytes();assert hashlib.sha256(raw).hexdigest()==SHA
    text=raw.decode();assert text.count(OLD)==1
    changed=text.replace(OLD,NEW)
    assert changed.replace(NEW,OLD)==text
    (HERE/'gemma4_attention_probability_cast.cuh').write_text(changed)
    path='include/mirage/persistent_kernel/tasks/gemma4/gemma4_attention.cuh'
    patch=''.join(difflib.unified_diff(text.splitlines(True),changed.splitlines(True),fromfile='a/'+path,tofile='b/'+path))
    (HERE/'probability_cast.patch').write_text(patch)
if __name__=='__main__':main()
