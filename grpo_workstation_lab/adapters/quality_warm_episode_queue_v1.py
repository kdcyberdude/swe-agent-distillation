"""Four fixed engineering pilot episodes,900s each; failedattempts remain failures."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
from types import FunctionType

R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path[:0]=[str(G/'orchestration'),str(G/'adapters')]
import launch_postupdate27_parallel_parent_v1 as old
import launch_long32k_summary_actor_parent_v1 as actors
import quality_warm_sync_v1 as probe
import postupdate27_pair_entry_v1 as frozen
from real5_matched_cast_group_entry_v1 import owner_gate
from group_rollout_real5_v1 import run_bounded
from real5_cleanup_v1 import AttemptDockerCleanup

ID='QUALITYWARMACTORPILOT1';UNIT='grpo-lab-qualitywarmactorpilot1.service'
require,load,p=old.require,old.load,old.p
# SavedHTTP is alreadydurable: use directjoin with warmactor instead of exclusivewait writer.
class ReadOnlyProbe:
    controls=probe.controls
    join=staticmethod(probe._native_join)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--manifest',type=Path,required=True);args=ap.parse_args()
    path=args.manifest.resolve();m=load(path)
    require(path.parent==G/'experiments'/ID and m['id']==ID and m['unit']==UNIT
        and m['validation_only'] is True and m['optimizer_admission'] is False
        and m['canonical_matched_policy_qualified'] is False,'Fresh validation engineering pilot required')
    FunctionType(owner_gate.__code__,{**owner_gate.__globals__,'UNIT':UNIT})(path.parent)
    old.parent.verify_pins(m['source_sha256'])
    bounds=load(path.parent/'parent_quality_effective_bounds_v1.json')
    require(bounds['process_MemoryMax_bytes']==4294967296 and bounds['Docker_memory_limit_bytes']==8589934592,
        'Exact process/Docker bounds required')
    sync_m=load(Path(m['sync_manifest']));sync=load(Path(m['sync_result']))
    require(sync['status']=='complete_all3PP_native_request_active_adapter_bytes_and_scores_verified'
        and sync['request_count']==4 and sync['adapter_loaded_and_selected_on_all3PP_verified'] is True
        and sync['adapter_tensor_sha256']==m['adapter_tensor_sha256'],'Fresh sameactor neutral4/allPP sync required')
    expected=[(1,'rich_3471','base',2026100200),(1,'rich_3471','candidate',2026100200),
        (78,'fastapi_14616','candidate',2026100201),(78,'fastapi_14616','base',2026100201)]
    commands=m['quality_commands']
    require([(x['task_number'],x['instance_id'],x['arm'],x['seed']) for x in commands]==expected
        and m['episode_timeout_seconds']==900 and m['cleanup_timeout_seconds']==60,'Fixed fourqueue/bounds required')
    candidate={'actor':load(actors.PACKET)['actor']};rows=[]
    for ordinal,row in enumerate(commands):
        probe.service_gate(sync_m)
        owner,selected=old._selected_snapshot_native(candidate)
        require(owner==sync_m['original_service_owner'] and selected['workers']==sync_m['workers'],'Original warmed actor changed')
        run_dir=Path(row['argv'][row['argv'].index('--output-dir')+1])
        require(run_dir.is_relative_to(path.parent) and run_dir.name==f'attempt_{ordinal:02d}_seed_{row["seed"]}'
            and not run_dir.exists(),'Create-only exact pilotattempt required')
        run_dir.parent.mkdir(mode=0o700,parents=True,exist_ok=True);old.create_private(run_dir)
        result={'ordinal':ordinal,'task_number':row['task_number'],'instance_id':row['instance_id'],
            'arm':row['arm'],'seed':row['seed'],'strict_single_attempt_success':False,'resolved':False,
            'retry_count':0,'episode_timeout_seconds':900,'mode':'engineering_heldout_diagnostic_only',
            'canonical_matched_policy_qualified':False,'quality_or_learning_gain_claim':False}
        try:
            code=run_bounded(row['argv'],run_dir,900,{**os.environ,**row['required_environment'],
                'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','CUDA_VISIBLE_DEVICES':''})
            require(code==0,'Episode returned nonzero; originalrawattemptretained')
            probe.service_gate(sync_m)
            verified=frozen.validate_episode(row,run_dir,sync_m,ReadOnlyProbe)
            result.update(verified,status='complete',strict_single_attempt_success=verified['resolved'],
                quality_or_learning_gain_claim=False)
        except (Exception,) as error:
            result.update(status='failed_counted_as_failure',error=traceback.format_exc(limit=20),
                failure_type='timeout' if isinstance(error,TimeoutError) else 'episode_or_capture_failure')
        finally:
            cleanup=AttemptDockerCleanup(max_seconds=60)(run_dir)
            p.create(run_dir/'parent_owned_Docker_cleanup_v1.json',cleanup)
        require(cleanup['reconciled'] is True,'OwnedDocker cleanup unresolved; unsafe to continue queue')
        result['Docker_cleanup_verified']=True
        after_owner,after_selected=old._selected_snapshot_native(candidate)
        require(after_owner==owner and after_selected['workers']==selected['workers'],'Original actor changed during attempt')
        p.create(path.parent/f'episode_{ordinal}_result.json',result);rows.append(result)
    graders={(x.get('grader_version'),x.get('grader_image_id')) for x in rows if x['status']=='complete'}
    require(len(graders)<=1,'Actual completedpilot graders differ')
    result={'status':'four_prespecified_engineering_pilot_attempts_complete','results':rows,
        'attempt_count':4,'strict_single_attempt_success_count':sum(x['strict_single_attempt_success'] for x in rows),
        'failed_or_timeout_attempts':sum(x['status']!='complete' for x in rows),
        'all_same_hardware_5090':True,'canonical_matched_policy_qualified':False,
        'quality_or_learning_gain_claim':False,'validation_only':True,'optimizer_steps':0,
        'scope':'Two fixed counterbalancedtaskpairs onone unchangedwarm5090actor;900s each,failed/timeouts countsasfailures,no retries. Transport/verifieroutcomes are engineeringpilot evidence,not canonical learninggain.'}
    p.create(path.parent/'result.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='results'}),flush=True)


if __name__=='__main__':main()
