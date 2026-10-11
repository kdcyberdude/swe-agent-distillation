"""Exact private native maxseq2/no-speculation warmup helper transformations."""
import hashlib
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');A=ROOT/'grpo_workstation_lab/adapters'
WARMUP=A/'vllm30_v2_natural4_warmup_v1.py';WARMUP_SHA='714adcd90c033d205a71e7967b7a50ba693f6691fabdb51338602c079f4f219a'
IDS=('_warmup_0_','_warmup_1_')

def require(ok,message):
    if not ok:raise ValueError(message)

def changed(original,seams,label):
    result=original
    for old,new in seams:
        require(result.count(old)==1,'One '+label+' source seam');result=result.replace(old,new)
    inverse=result
    for old,new in reversed(seams):inverse=inverse.replace(new,old)
    require(inverse==original,'Whole '+label+' inverse outside declared warmup protocol')
    return result

def warmup_source(raw):
    require(hashlib.sha256(raw).hexdigest()==WARMUP_SHA,'Exact original single-warmup classifier')
    original=raw.decode()
    seams=(('WARMUP_ID = "_warmup_0_"','WARMUP_IDS = ("_warmup_0_", "_warmup_1_")'),('req_id != WARMUP_ID','req_id not in WARMUP_IDS'),('if req_id == WARMUP_ID:','if req_id in WARMUP_IDS:'))
    return original,changed(original,seams,'native warmup ID membership')

def resident_source(original):
    before="""        if getattr(runner, "_grpo_v5_warmup_registered", False):
            raise ValueError("duplicate internal sampler warmup")
        runner._grpo_v5_warmup_registered = True
        runner._grpo_v5_warmup_pending = {native_request_id}"""
    after="""        seen = getattr(runner, "_grpo_v5_warmup_registered", set())
        expected = ("_warmup_0_", "_warmup_1_")
        if type(seen) is not set or len(seen) >= 2 or native_request_id != expected[len(seen)]:
            raise ValueError("duplicate or reordered native M2 internal sampler warmup")
        seen.add(native_request_id)
        runner._grpo_v5_warmup_registered = seen
        pending = getattr(runner, "_grpo_v5_warmup_pending", set())
        pending.add(native_request_id)
        runner._grpo_v5_warmup_pending = pending"""
    finish="""        pending.remove(native_request_id)
        return {"event": "internal_sampler_warmup_finished", "native_request_id": native_request_id}"""
    newfinish="""        pending.remove(native_request_id)
        runner._grpo_v2_warmup_ids.remove(native_request_id)
        if not pending:
            runner._grpo_v5_warmup_closed = True
        return {"event": "internal_sampler_warmup_finished", "native_request_id": native_request_id}"""
    guard="""    if require_known_warmup_id(native_request_id, pending):
"""
    newguard=guard+"""        if (getattr(runner, "_grpo_v5_warmup_registered", set()) != {"_warmup_0_", "_warmup_1_"} or
                getattr(runner, "_grpo_v2_warmup_seen", set()) != {"_warmup_0_", "_warmup_1_"} or
                getattr(runner, "_grpo_v2_warmup_batch_index", 0) != 4 or
                getattr(runner, "_grpo_v2_warmup_ids", set()) != pending):
            raise ValueError("native M2 warmup registration/batches/drain differ")
"""
    external="""    ids = getattr(request, "prompt_token_ids", None)"""
    newexternal="""    if getattr(runner, "_grpo_v5_warmup_closed", False) is not True or getattr(runner, "_grpo_v5_warmup_pending", set()):
        raise ValueError("native M2 warmup must drain before external ACTING")
"""+external
    return changed(original,((before,after),(guard,newguard),(finish,newfinish),(external,newexternal)),'resident M2 warmup')

def sampler_source(original):
    before="""        if getattr(runner, "_grpo_v2_warmup_seen", False):
            raise ValueError("duplicate internal sampler warmup at sampler tap")
        runner._grpo_v2_warmup_seen = True
        runner._grpo_v2_warmup_ids = {req.req_id}"""
    after="""        seen = getattr(runner, "_grpo_v2_warmup_seen", set())
        expected = ("_warmup_0_", "_warmup_1_")
        if type(seen) is not set or len(seen) >= 2 or req.req_id != expected[len(seen)]:
            raise ValueError("duplicate or reordered native M2 sampler tap warmup")
        seen.add(req.req_id)
        runner._grpo_v2_warmup_seen = seen
        ids = getattr(runner, "_grpo_v2_warmup_ids", set())
        ids.add(req.req_id)
        runner._grpo_v2_warmup_ids = ids"""
    batch="""    if any(require_known_warmup_id(req_id, warmup_ids) for req_id in ids):
        if ids != ["_warmup_0_"]:
            raise ValueError("mixed or changed internal sampler warmup batch")
        return  # Internal kernel exercise emits no actor worker receipt."""
    newbatch="""    known = [require_known_warmup_id(req_id, warmup_ids) for req_id in ids]
    if any(known):
        step = getattr(runner, "_grpo_v2_warmup_batch_index", 0)
        batches = [["_warmup_0_", "_warmup_1_"], ["_warmup_0_", "_warmup_1_"], ["_warmup_0_", "_warmup_1_"], ["_warmup_0_"]]
        if not all(known) or type(step) is not int or step not in range(4) or ids != batches[step]:
            raise ValueError("mixed, reordered or changed native M2 sampler warmup batch")
        runner._grpo_v2_warmup_batch_index = step + 1
        return  # Exact native internal kernel exercise emits no actor worker receipt."""
    external="""    if not hasattr(runner, "_grpo_v2_requests"):"""
    newexternal="""    if getattr(runner, "_grpo_v5_warmup_closed", False) is not True or getattr(runner, "_grpo_v2_warmup_ids", set()):
        raise ValueError("native M2 sampler warmup must drain before external ACTING")
"""+external
    return changed(original,((before,after),(batch,newbatch),(external,newexternal)),'sampler M2 warmup')
