"""Exact existing-session graphics exception; foreign CUDA compute still rejects."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from e2b_actor_density_v1 import LAB,UUIDS,sample,tree,require,write

QUERY=['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_gpu_memory','--format=csv,noheader,nounits']
EXCLUDED_UUID='GPU-de4ab831-1ea8-9d1b-1077-336952bb134c'


def process_identity(pid):
    path=Path('/proc')/str(pid);fields=(path/'stat').read_text().rsplit(')',1)[1].split()
    raw=(path/'cmdline').read_bytes()
    return {'pid':pid,'start_ticks':int(fields[19]),'UID':path.stat().st_uid,
        'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'argv_sha256':hashlib.sha256(raw).hexdigest(),'cwd':os.readlink(path/'cwd'),'exe':os.readlink(path/'exe')}


def compute_snapshot():
    began=time.time_ns();result=subprocess.run(QUERY,capture_output=True,text=True,timeout=3,check=True)
    rows=[]
    for line in result.stdout.splitlines():
        if not line.strip():continue
        pid,uuid,memory=[part.strip() for part in line.split(',')]
        rows.append({'pid':int(pid),'uuid':uuid,'memory_mib':memory})
    return {'wall_time_ns':began,'finished_wall_time_ns':time.time_ns(),'command':QUERY,
        'raw_stdout':result.stdout,'raw_stderr':result.stderr,'row_count':len(rows),'rows':rows}


def verified_graphics(gpu,owner,exception,identity,compute):
    require(exception['allowed_training_graphics_gpus']==[0] and exception['expected_sole_compute_uuid']==EXCLUDED_UUID,
        'Only fixedGPU0 graphics/excludedGPU6 compute session supported')
    same=all(identity.get(key)==exception.get(key) for key in
        ('pid','start_ticks','UID','boot_id','argv_sha256','cwd','exe'))
    actual={row['uuid'] for row in compute['rows'] if row['pid']==exception['pid']}
    return (gpu==0 and owner['pid']==exception['pid'] and owner['type']=='G' and same and
        actual=={EXCLUDED_UUID} and not any(row['pid']==exception['pid'] and row['uuid'] in
            (UUIDS[0],UUIDS[2]) for row in compute['rows']))


def check_owners(parent,indices,baseline,output,*,graphics_exception=None,
                 sampler=sample,process_tree=tree,identity_reader=process_identity,compute_reader=compute_snapshot):
    snapshot=sampler(LAB);processes=process_tree(parent)
    graphics={i:{o['pid'] for o in baseline['gpus'][i]['owners'] if o['type']=='G'} for i in indices}
    unexpected=[];checks=[];identity=compute=None
    for gpu in indices:
        for owner in snapshot['gpus'][gpu]['owners']:
            if owner['pid'] in processes:continue
            is_session=graphics_exception is not None and owner['pid']==graphics_exception['pid']
            if is_session:
                event={'wall_time_ns':time.time_ns(),'gpu':gpu,'owner':owner,'graphics_exception':graphics_exception}
                try:
                    if compute is None:compute=compute_reader();identity=identity_reader(owner['pid'])
                    event.update(compute_snapshot=compute,current_process_identity=identity,
                        passed=verified_graphics(gpu,owner,graphics_exception,identity,compute))
                except Exception as error:event.update(passed=False,error=type(error).__name__+': '+str(error))
                checks.append(event)
                if event['passed']:continue
            elif owner['type']=='G' and owner['pid'] in graphics[gpu]:continue
            unexpected.append({'gpu':gpu,'owner':owner})
    if checks:
        with (output/'graphics-session-checks.jsonl').open('a') as stream:
            for event in checks:stream.write(json.dumps(event,allow_nan=False)+'\n')
    if unexpected:
        write(output/'owner-rejection.json',{'unexpected_owners':unexpected,'snapshot':snapshot,
            'fresh_descendant_start_identities':processes,'parent_pid':parent,'graphics_session_checks':checks,
            'sampling_order':'nvidia-smi owners -> fresh ancestry; exact external G session -> fresh compute rows and /proc identity',
            'scope':'No wildcard process exemption; computeC/C+G, changed start/argv and foreign owners reject'})
    require(not unexpected,'Foreign or unverifiable GPU owner appeared; exact evidence retained')
    return snapshot,processes
