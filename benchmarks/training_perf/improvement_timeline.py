"""Build an offline four-recipe timeline from retained metadata; no training calls."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import signal
import time
from urllib.parse import quote
from zoneinfo import ZoneInfo
from simple_hardware_overview import PROGRESS, counter_sources, make_overview

ROOT=Path(__file__).resolve().parents[2]
OUTPUT=ROOT/'benchmarks/results/training_perf'
RESEARCH=ROOT/'benchmarks/training_perf/research'
QUEUE=OUTPUT/'gpu_queue/jobs'
CATALOG=Path(__file__).with_name('improvement_timeline_sources.json')
TEMPLATE=Path(__file__).with_name('improvement_timeline.html')
SIMPLE_TEMPLATE=Path(__file__).with_name('simple_improvement_timeline.html')
STATE=OUTPUT/'optimization-stage-status.json'
QUEUE_STATUS=OUTPUT/'gpu_queue/status.json'
DISPATCH=RESEARCH/'four-recipe-dispatch-timeline-resume-20261009-v1.json'
RECIPES={'small_sft':'Small SFT · E2B','large_sft':'Large SFT · Gemma 4 31B QAT','small_grpo':'Small GRPO · E2B','large_grpo':'Large GRPO · Gemma 4 31B QAT'}
STATE_KEYS=dict(zip(RECIPES,('E2B SFT','Gemma4 31B QAT SFT','E2B GRPO','Gemma4 31B QAT GRPO')))
IST=ZoneInfo('Asia/Kolkata')


def instant(value):
    if not isinstance(value,str):return None
    try:
        d=datetime.fromisoformat(value.replace('Z','+00:00'))
        return d.astimezone(timezone.utc).isoformat() if d.tzinfo else None
    except ValueError:return None


def finite(value):return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)
def nested(value,key):
    for part in key.split('.'):
        if not isinstance(value,dict):return None
        value=value.get(part)
    return value


class Metadata:
    def __init__(self):self.links={};self.warnings=[];self.bytes_read=0;self.cache={}
    def load(self,path,large=False):
        path=Path(path)
        if not path.is_absolute():path=ROOT/path
        if str(path) in self.cache:return self.cache[str(path)]
        try:
            size=path.stat().st_size
            if size>(32 if large else 8)*2**20 or self.bytes_read+size>160*2**20:
                self.warnings.append('Metadata budget excludes '+str(path));return None
            raw=path.read_bytes();self.bytes_read+=len(raw);value=None if path.suffix=='.md' else json.loads(raw)
            self.links[str(path)]=dict(path=str(path),href=quote(os.path.relpath(path,OUTPUT),safe='/'),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),verification='Exact metadata bytes read by builder')
            self.cache[str(path)]=value
            return value
        except (OSError,ValueError) as e:
            self.warnings.append(str(path)+': '+str(e));return None
    def evidence(self,path):
        path=Path(path);path=path if path.is_absolute() else ROOT/path
        if str(path) not in self.links:self.load(path)
        return self.links.get(str(path))


def recipe(label,decision=''):
    text=(label+' '+decision).lower()
    if re.search(r'grpo31|31b[_ -]grpo|large[_ -]grpo|31b.*acting|original_base.*31',text) or ('31b' in text and 'grpo' in text):return 'large_grpo'
    if re.search(r'e2b_next_train|e2b_graph_cycle|e2b_resident|e2b_decode|e2b_head_|e2b_actor_|small[_ -]grpo|e2b.*grpo',text):return 'small_grpo'
    if re.search(r'sft31|31b[_ -]sft|large[_ -]sft',text):return 'large_sft'
    if 'e2b' in text or 'small sft' in text or label.lower().startswith(('low_precision_native_wide_down_capture_resume_','low_precision_actual_wide_fp8_screen_resume_')):return 'small_sft'
    return None


def small_text(value):
    if isinstance(value,str):return value[:700]
    return json.dumps(value,ensure_ascii=False)[:700] if value else ''


def work_text(value):
    if not isinstance(value,dict):return small_text(value)
    fields=('label','job','status','scope','decision','dependency','reason','prepared','queued','required','resources')
    text='; '.join(k+': '+small_text(value[k]) for k in fields if value.get(k) is not None)
    return text[:1000] if text else small_text(value)


def walk_paths(value):
    if isinstance(value,dict):
        for k,v in value.items():
            if k not in ('source_sha256','evidence_sha256','per_task','per_repo','per_family'):yield from walk_paths(v)
    elif isinstance(value,list):
        for v in value:yield from walk_paths(v)
    elif isinstance(value,str) and '/gpu_queue/jobs/' in value:yield value


def known_result_paths():
    """Only compact, declared decision schemas; no tensor or journal discovery."""
    groups=(('gQ',QUEUE,'sft31_current_case*_FP64_gQ_*/worker/result.json'),
        ('gQ_CPU',RESEARCH,'sft31-current-case*-FP64-gQ-independent-readout-resume-*-result-*.json'),
        ('VJP',QUEUE,'e2b_current_attention_VJP_joined_resume_*/worker/current-full-VJP-result.json'),
        ('VJP_CPU',QUEUE,'e2b_current_attention_VJP_joined_independent_CPU_*/worker/current-full-VJP-independent-result.json'),
        ('startup',QUEUE,'sft31_row_only_full_init_*/worker/result.json'))
    for kind,base,pattern in groups:
        for path in sorted(base.glob(pattern))[:128]:yield kind,path
    placement=RESEARCH/'sft31-current-hardware-aware-placement-current-resume-20261011-closed-observation-v1.json'
    if placement.exists():yield 'placement',placement
    recovered=RESEARCH/'sft31-current-placement-postcheck-recovery-resume-20261011-closed-observation-v2.json'
    if recovered.exists():yield 'placement',recovered


def layout_pair_binding(data,meta,job,qualification_time):
    """Bind this declared layout decision to its direct CPU receipt and six ranks."""
    links=[];binding=data['operation'];directory=Path(binding['job']);hashes=data['evidence_SHA256']
    def bound(path,expected=hashes):
        path=Path(path);link=meta.evidence(path)
        if not link or expected.get(str(path))!=link['sha256']:
            raise ValueError('Current layout metadata SHA join missing: '+str(path))
        links.append(link);return meta.load(path)
    ap=Path(binding['admitted_plan']);manifest=Path(binding['manifest'])
    if ap!=RESEARCH/'sft31-current-cached6-layout-reuse-resume-20261009-admitted-plan-v1.json' or manifest!=RESEARCH/'sft31-current-cached6-layout-reuse-resume-20261009-manifest-admitted-v1.json':
        raise ValueError('Current layout admitted packet path mismatch')
    plan=bound(ap);mf=bound(manifest);outer=bound(directory/'job.json');launch=bound(directory/'launch.json');receipt=bound(directory/'receipt.json')
    sources={**plan['source_sha256'],str(ap):meta.evidence(ap)['sha256']}
    if outer!=mf or any(row.get('gpus')!=list(range(6)) for row in (outer,launch,receipt)) or outer['source_sha256']!=launch['source_sha256'] or sources!=outer['source_sha256'] or launch['job_sha256']!=meta.evidence(manifest)['sha256'] or launch['uuids']!=plan['GPU_UUIDs'] or receipt!=data['outer_pair_receipt'] or receipt.get('exit_code')!=0 or receipt.get('timed_out') is not False or receipt.get('resource_violation') or receipt['wall_seconds']!=data['outer_pair_wall_seconds']:
        raise ValueError('Current layout actual GPU manifest/source/receipt mismatch')
    command=[str(directory/'worker') if token=='{output}' else token for token in outer['command']]
    if outer.get('kind')!='performance' or outer.get('cpu_threads')!=24 or outer.get('worker_threads')!=4 or outer.get('max_ram_gib')!=208 or outer.get('timeout_seconds')!=1440 or any(row.get('command')!=command for row in (launch,receipt)) or plan.get('default_off') is not False or plan.get('dispatch_allowed') is not True:
        raise ValueError('Current layout actual GPU command/resource envelope mismatch')
    cpu=OUTPUT/'sft31_current_layout_CPU_readout_resume_20261009_v2';cpu_launch=meta.load(cpu/'launch.json');cpu_receipt=meta.load(cpu/'receipt.json')
    for path in (cpu/'launch.json',cpu/'receipt.json'):links.append(meta.evidence(path))
    if not cpu_launch or not cpu_receipt or cpu_receipt.get('launch_sha256')!=meta.evidence(cpu/'launch.json')['sha256']:
        raise ValueError('Current layout direct CPU launch SHA join missing')
    cpu_ap=RESEARCH/'sft31-current-cached6-layout-reuse-readout-resume-20261009-admitted-plan-v2.json';cpu_plan=bound(cpu_ap)
    cpu_mf=RESEARCH/'sft31-current-cached6-layout-reuse-readout-resume-20261009-manifest-admitted-v2.json'
    if cpu_launch.get('manifest',{}).get('path')!=str(cpu_mf):raise ValueError('Current layout CPU manifest path mismatch')
    cpu_manifest=bound(cpu_mf,{str(cpu_mf):cpu_launch['manifest']['sha256']})
    output=RESEARCH/'sft31-current-cached6-layout-reuse-readout-resume-20261009-result-v2.json'
    command=[str(ROOT/'benchmarks/.venv/bin/python'),str(RESEARCH/'sft31-current-cached6-layout-reuse-readout-resume-20261009-reader-v2.py'),'--run','--plan',str(cpu_ap),'--output',str(output)]
    if cpu_manifest['source_sha256']!={**cpu_plan['source_sha256'],str(cpu_ap):meta.evidence(cpu_ap)['sha256']} or cpu_plan['operation']!=binding or cpu_plan['expected_result']!=str(output) or cpu_manifest.get('kind')!='cpu' or cpu_manifest.get('gpus')!=[] or any(row.get('command')!=command for row in (cpu_launch,cpu_receipt,cpu_manifest)) or cpu_launch.get('queue_used') is not False or cpu_receipt.get('exit_code')!=0 or cpu_receipt.get('reason')!='completed':
        raise ValueError('Current layout actual direct CPU command/manifest mismatch')
    if cpu_manifest.get('cpu_threads')!=1 or cpu_manifest.get('worker_threads')!=1 or cpu_manifest.get('max_ram_gib')!=1 or cpu_manifest.get('timeout_seconds')!=220 or any(row.get('default_off') is not False or row.get('dispatch_allowed') is not True for row in (cpu_plan,cpu_manifest)):
        raise ValueError('Current layout admitted CPU resource envelope mismatch')
    start,finish,created=instant(cpu_launch.get('started_utc')),instant(cpu_receipt.get('finished_utc')),instant(data.get('created_utc'))
    if not start or not finish or not created or not job['finish_utc']<=start<=created<=finish or instant(qualification_time)!=finish:
        raise ValueError('Current layout actual CPU decision clock mismatch')
    resources=data['CPU_resources']
    if any(row.get('CPU_affinity')!=[44] or row.get('math_threads')!=1 or row.get('AS_bytes')!=2**30 or row.get('GPU_calls')!=0 for row in (cpu_launch,cpu_receipt)) or resources.get('affinity')!=[44] or resources.get('math_threads')!=1 or resources.get('GPU_calls')!=0 or resources.get('framework_imports')!=0 or not 0<resources['seconds']<=180 or not 0<cpu_receipt['wall_seconds']<=220 or resources['peak_RSS_bytes']>2**30:
        raise ValueError('Current layout actual CPU resource scope mismatch')
    reuse=data['pilot_quality_reuse'];proof=data['initializer_exact_state_proof_reused']
    if reuse.get('arm_mapping')!={'candidate':'old_row_only_candidate','control':'old_row_only_candidate'} or reuse.get('cache_immutable_source_and_actual_versions_verified') is not True or reuse.get('floating_hashes_are_not_quality_gates') is not True or proof.get('all_six_state_and_aliases_exact') is not True or proof.get('LoRA_seed')!=7 or proof.get('managed_frozen_projections')!=410 or proof.get('forward_calls')!=0 or {x.get('function') for x in data['source_adapter_proofs']}!={'closed','witness','outer','child','pilot_reuse','isolation'} or any(x.get('whole_source_inverse') is not True for x in data['source_adapter_proofs']):
        raise ValueError('Current layout source/initializer/pilot reuse scope mismatch')
    peak=data['resource_utilization_reference']['nominal_dense_BF16_TFLOPs']
    if peak!=1124.1 or data.get('bandwidth_utilization') is not None:raise ValueError('Current layout measured utilization denominator mismatch')
    for arm in ('control','candidate'):
        loop=data['performance'][arm]
        if loop.get('updates')!=6 or loop.get('input_tokens')!=58910 or loop.get('target_tokens')!=2365 or not finite(loop.get('seconds')) or loop['seconds']<=0 or not math.isclose(loop['input_tokens_per_second'],58910/loop['seconds'],rel_tol=1e-10) or not math.isclose(loop['estimated_mfu_pct_of_nominal_dense_bf16'],100*loop['useful_model_training_flops_estimate_total']/(loop['seconds']*peak*1e12),rel_tol=1e-10):
            raise ValueError('Current layout original6 loop/MFU denominator mismatch')
        cache_rows=data['layout_receipts'][arm];exports=data['full_export_proofs'][arm]
        if len(cache_rows)!=6 or len(exports)!=6 or [x.get('rank') for x in cache_rows]!=list(range(6)) or [x.get('rank') for x in exports]!=list(range(6)):
            raise ValueError('Current layout complete six-rank evidence missing')
        for rank in range(6):
            path=directory/'worker'/arm;cache=bound(path/f'layout-reuse-rank{rank}.json');runtime=bound(path/f'packed-retention-rank{rank}.json');init=bound(path/f'row-only-initializer-rank{rank}.json');stats=cache['stats'];witness=runtime['queue_ancestor_lease_witness']
            if cache!=cache_rows[rank] or cache.get('mode')!=arm or cache.get('completed') is not True or cache.get('plan_sha256')!=meta.evidence(ap)['sha256'] or cache.get('helper_sha256')!=plan['source_sha256'][str(RESEARCH/'sft31-current-cached6-layout-reuse-resume-20261009-helper-v1.py')] or cache.get('native_source_sha256')!=plan['source_sha256'][str(ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py')] or cache.get('original_functions_restored') is not True or cache.get('no_new_GPU_cache_or_FSDP_scheduler') is not True or cache.get('no_numerical_or_quality_promotion') is not True or stats.get('full_native_source_inverse') is not True or stats.get('methods_restored') is not True or stats.get('new_repack_arithmetic') is not False or any(stats.get(k)!=0 for k in ('new_collectives','new_CUDA_streams','new_CUDA_synchronizations')):
                raise ValueError('Current layout actual cache/source/lifecycle mismatch')
            if arm=='candidate' and (stats.get('enabled') is not True or stats.get('immutable_versions_unchanged') is not True or stats.get('owned_cache_empty_after_close') is not True or stats.get('maximum_entries')!=240 or stats.get('cap_bytes')!=16535715840 or stats.get('maximum_CPU_layout_bytes')!=16535715840):
                raise ValueError('Current layout immutable versions/cap/cleanup mismatch')
            if arm=='control' and (stats.get('enabled') is not False or stats.get('scope')!='original_one_current_layer' or stats.get('cap_bytes')!=306561024 or stats.get('cache_cleanup_owner')!='original_native_lifecycle'):
                raise ValueError('Current layout original control cache mismatch')
            if runtime.get('rank')!=rank or runtime.get('mode')!=arm or runtime.get('completed') is not True or runtime.get('endpoint_updates')!=6 or runtime.get('executed_SFT_source_sha256')!='2149ba52e102297516766c4d9fbbeb492a800bb400a3631c36109f8bb9e8241f' or runtime.get('source_sha256')!=plan['source_sha256'] or runtime.get('actual_UUID')!=launch['uuids'][rank].removeprefix('GPU-') or runtime.get('original_native_methods_restored') is not True or runtime.get('fresh_initial_and_final_NLL') is not False or witness.get('source_closure_exact') is not True or witness.get('outer_launch_sha256')!=meta.evidence(directory/'launch.json')['sha256'] or witness.get('outer_job_sha256')!=launch['job_sha256'] or witness.get('conflict_probes_blocked')!=7 or witness.get('duplicate_lease_acquisition') is not False:
                raise ValueError('Current layout actual rank source/UUID/lease mismatch')
            if init.get('initializer_only') is not True or init.get('seed')!=7 or init.get('managed_frozen_projections')!=410 or init.get('earned_full_state_proof')!=proof or init.get('no_additional_state_D2H') is not True or exports[rank].get('all_exported_Adam_steps')!=6 or exports[rank].get('adapter_count')!=220 or hashes.get(str(path/f'rank{rank}.training-state.json'))!=exports[rank].get('metadata_sha256'):
                raise ValueError('Current layout complete initializer/Adam export mismatch')
    return finish,links


def grouped_pair_binding(data,meta,job,qualification_time):
    """Bind this declared layout decision to its direct CPU receipt and six ranks."""
    links=[];binding=data['operation'];directory=Path(binding['job']);hashes=data['evidence_SHA256']
    def bound(path,expected=hashes):
        path=Path(path);link=meta.evidence(path)
        if not link or expected.get(str(path))!=link['sha256']:
            raise ValueError('Current layout metadata SHA join missing: '+str(path))
        links.append(link);return meta.load(path)
    ap=Path(binding['admitted_plan']);manifest=Path(binding['manifest'])
    if ap!=RESEARCH/'sft31-current-grouped-training-binding-resume-20261009-admitted-plan-v2.json' or manifest!=RESEARCH/'sft31-current-grouped-training-binding-resume-20261009-manifest-admitted-v2.json':
        raise ValueError('Current layout admitted packet path mismatch')
    plan=bound(ap);mf=bound(manifest);outer=bound(directory/'job.json');launch=bound(directory/'launch.json');receipt=bound(directory/'receipt.json')
    sources={**plan['source_sha256'],str(ap):meta.evidence(ap)['sha256']}
    if outer!=mf or any(row.get('gpus')!=list(range(6)) for row in (outer,launch,receipt)) or outer['source_sha256']!=launch['source_sha256'] or sources!=outer['source_sha256'] or launch['job_sha256']!=meta.evidence(manifest)['sha256'] or launch['uuids']!=plan['GPU_UUIDs'] or receipt!=data['outer_pair_receipt'] or receipt.get('exit_code')!=0 or receipt.get('timed_out') is not False or receipt.get('resource_violation') or receipt['wall_seconds']!=data['outer_pair_wall_seconds']:
        raise ValueError('Current layout actual GPU manifest/source/receipt mismatch')
    command=[str(directory/'worker') if token=='{output}' else token for token in outer['command']]
    if outer.get('kind')!='performance' or outer.get('cpu_threads')!=24 or outer.get('worker_threads')!=4 or outer.get('max_ram_gib')!=208 or outer.get('timeout_seconds')!=1440 or any(row.get('command')!=command for row in (launch,receipt)) or plan.get('default_off') is not False or plan.get('dispatch_allowed') is not True:
        raise ValueError('Current layout actual GPU command/resource envelope mismatch')
    cpu=ROOT/'benchmarks/results/training_perf/sft31_current_grouped_training_binding_CPU_readout_resume_20261009_v4'
    cpu_launch=meta.load(cpu/'launch.json');cpu_receipt=meta.load(cpu/'receipt.json')
    for path in (cpu/'launch.json',cpu/'receipt.json'):links.append(meta.evidence(path))
    cpu_ap=RESEARCH/'sft31-current-grouped-training-binding-resume-20261009-readout-admitted-plan-v4.json';cpu_plan=bound(cpu_ap)
    output=RESEARCH/'sft31-current-grouped-training-binding-resume-20261009-readout-result-v4.json'
    launcher=RESEARCH/'sft31-current-grouped-training-binding-resume-20261009-readout-binding-launcher-v4.py'
    command=['/usr/bin/python3',str(launcher),'--run','--plan',str(cpu_ap),'--output',str(output)]
    if not cpu_launch or not cpu_receipt or cpu_launch.get('admission')!={'path':str(cpu_ap),'sha256':meta.evidence(cpu_ap)['sha256']} or any(row.get('command')!=command for row in (cpu_launch,cpu_receipt)) or cpu_receipt.get('exit_code')!=0 or cpu_receipt.get('timed_out') is not False or cpu_plan['operation']!=binding or cpu_plan['expected_result']!=str(output) or cpu_plan.get('default_off') is not False or cpu_plan.get('dispatch_allowed') is not True:
        raise ValueError('Grouped direct CPU admission/command/closure mismatch')
    if cpu_launch.get('CPU_affinity')!=[44] or cpu_launch.get('AS_bytes')!=2**30 or cpu_launch.get('timeout_seconds')!=220 or not isinstance(cpu_launch.get('PID'),int):
        raise ValueError('Grouped direct CPU resource envelope mismatch')
    launcher_binding=cpu_plan['binding_launcher_v4'];reader_path=RESEARCH/'sft31-current-grouped-training-binding-resume-20261009-readout-reader-v2.py'
    if launcher_binding['launcher']!={'path':str(launcher),'sha256':hashes.get(str(launcher))} or launcher_binding['immutable_reader']!={'path':str(reader_path),'sha256':'e64236793d6f99c7ffdebab07b935b2508a76ebb088177294d5a218cdd67aa64'} or launcher_binding.get('override_fields')!=['BOUND','AP','RESULT','inherited.quality_reference']:
        raise ValueError('Grouped immutable qualification function/decl-only launcher binding mismatch')
    start,finish,created=instant(cpu_launch.get('started_utc')),instant(cpu_receipt.get('finished_utc')),instant(data.get('created_utc'))
    if not start or not finish or not created or not job['finish_utc']<=start<=created<=finish or instant(qualification_time)!=finish:
        raise ValueError('Grouped actual CPU decision clock mismatch')
    resources=data['CPU_resources']
    if resources.get('affinity')!=[44] or resources.get('math_threads')!=1 or resources.get('GPU_calls')!=0 or resources.get('framework_imports')!=0 or not 0<resources['seconds']<=180 or not 0<cpu_receipt['wall_seconds']<=220 or resources['peak_RSS_bytes']>2**30:
        raise ValueError('Grouped actual CPU resource scope mismatch')
    reuse=data['pilot_quality_reuse'];proof=data['initializer_exact_state_proof_reused']
    if reuse.get('arm_mapping')!={'candidate':'old_row_only_candidate','control':'old_row_only_candidate'} or reuse.get('cache_immutable_source_and_actual_versions_verified') is not True or reuse.get('floating_hashes_are_not_quality_gates') is not True or proof.get('all_six_state_and_aliases_exact') is not True or proof.get('LoRA_seed')!=7 or proof.get('managed_frozen_projections')!=410 or proof.get('forward_calls')!=0 or {x.get('function') for x in data['source_adapter_proofs']}!={'closed','witness','outer','child','pilot_reuse','isolation'} or any(x.get('whole_source_inverse') is not True for x in data['source_adapter_proofs']):
        raise ValueError('Current layout source/initializer/pilot reuse scope mismatch')
    peak=data['resource_utilization_reference']['nominal_dense_BF16_TFLOPs']
    if peak!=1124.1 or data.get('bandwidth_utilization') is not None:raise ValueError('Current layout measured utilization denominator mismatch')
    for arm in ('control','candidate'):
        loop=data['performance'][arm]
        if loop.get('updates')!=6 or loop.get('input_tokens')!=58910 or loop.get('target_tokens')!=2365 or not finite(loop.get('seconds')) or loop['seconds']<=0 or not math.isclose(loop['input_tokens_per_second'],58910/loop['seconds'],rel_tol=1e-10) or not math.isclose(loop['estimated_mfu_pct_of_nominal_dense_bf16'],100*loop['useful_model_training_flops_estimate_total']/(loop['seconds']*peak*1e12),rel_tol=1e-10):
            raise ValueError('Current layout original6 loop/MFU denominator mismatch')
        cache_rows=data['layout_receipts'][arm];exports=data['full_export_proofs'][arm]
        if len(cache_rows)!=6 or len(exports)!=6 or [x.get('rank') for x in cache_rows]!=list(range(6)) or [x.get('rank') for x in exports]!=list(range(6)):
            raise ValueError('Current layout complete six-rank evidence missing')
        for rank in range(6):
            path=directory/'worker'/arm;cache=bound(path/f'layout-reuse-rank{rank}.json');runtime=bound(path/f'packed-retention-rank{rank}.json');init=bound(path/f'row-only-initializer-rank{rank}.json');stats=cache['stats'];witness=runtime['queue_ancestor_lease_witness']
            if cache!=cache_rows[rank] or cache.get('mode')!=arm or cache.get('completed') is not True or cache.get('plan_sha256')!=meta.evidence(ap)['sha256'] or cache.get('helper_sha256')!=plan['source_sha256'][str(RESEARCH/'sft31-current-cached6-layout-reuse-resume-20261009-helper-v1.py')] or cache.get('native_source_sha256')!=plan['source_sha256'][str(ROOT/'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py')] or cache.get('original_functions_restored') is not True or cache.get('original_packed_cache_and_FSDP_scheduler_unchanged') is not True or cache.get('CPU_layout_reuse_both_arms') is not True or cache.get('no_numerical_or_quality_promotion') is not True or stats.get('full_native_source_inverse') is not True or stats.get('methods_restored') is not True or stats.get('new_repack_arithmetic') is not False or any(stats.get(k)!=0 for k in ('new_collectives','new_CUDA_streams','new_CUDA_synchronizations')):
                raise ValueError('Current layout actual cache/source/lifecycle mismatch')
            if stats.get('enabled') is not True or stats.get('immutable_versions_unchanged') is not True or stats.get('owned_cache_empty_after_close') is not True or stats.get('maximum_entries')!=240 or stats.get('cap_bytes')!=16535715840 or stats.get('maximum_CPU_layout_bytes')!=16535715840 or stats.get('cache_cleanup_owner')!='candidate_context':
                raise ValueError('Grouped both-arm240 immutable CPU cache/version/cap/cleanup mismatch')
            rows=data['grouped_receipts'][arm]
            if len(rows)!=6 or [x.get('rank') for x in rows]!=list(range(6)):
                raise ValueError('Grouped actual all-six receipt coverage missing')
            grouped_row=bound(path/f'grouped-training-binding-rank{rank}.json');g=grouped_row['stats'];q=g['reuse'];enabled=(arm=='candidate')
            if grouped_row!=rows[rank] or grouped_row.get('mode')!=arm or grouped_row.get('plan_sha256')!=meta.evidence(ap)['sha256'] or grouped_row.get('binding_sha256')!=plan['source_sha256'][str(RESEARCH/'sft31-current-grouped-training-binding-resume-20261009-helper-v1.py')] or grouped_row.get('actual_training_hits_qualified') is not False or g.get('enabled') is not enabled or q.get('enabled') is not enabled or g.get('installed_MLPs')!=60 or any(g.get(k) is not True for k in ('model_source_inverse','policy_parameter_and_module_identity_unchanged','MLP_methods_restored','original_percall_dense_inputVJP_unchanged','LoRA_and_FSDP_scheduler_unchanged')):
                raise ValueError('Grouped actual source/binding/originalVJP/MLP lifetime mismatch')
            if g.get('model_original_sha256')!='299f43aa238020eee25c1c1acf9ffcf717c135320fc8e7b0dc7e9716688385b7' or g.get('model_fork_sha256')!='626d461ed5f67b4233ca5d3ded186cc5d9045904a6cf7d539d51d1442e5c2c37' or q.get('original_native_source_sha256')!='0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8' or q.get('executed_native_fork_sha256')!=('2eb43ec74824c1bd1af654c7c03d572d265e46d1eabd50f746723ae748b4491d' if enabled else '0c8dd417974f434467fdd6ef72d4b881bc07c7757a3fe17b2854aa47d05506e8') or any(q.get(k) is not True for k in ('source_inverse','methods_restored','retained_cache_empty_after_close')) or q.get('new_VJP_arithmetic') is not False or q.get('source_guard_failures')!=0:
                raise ValueError('Grouped exact native/model fork and empty cache/source mismatch')
            integers=('logical_slice_calls','full_group_GEMMs','sibling_hits','input_guard_misses','lifecycles','completed_lifecycles','interrupted_lifecycles','input_pairs_checked','same_input_pairs','maximum_retained_sibling_bytes');interrupt=q['interrupted_call_counts'];types=g['interrupted_exception_types']
            if any(type(q.get(k)) is not int or q[k]<0 for k in integers) or set(interrupt)-{'0','1','2'} or set(types)-{'_StopRecomputationError'} or sum(interrupt.values())!=sum(types.values()) or sum(types.values())!=q['interrupted_lifecycles'] or q['lifecycles']!=q['completed_lifecycles']+q['interrupted_lifecycles'] or q['logical_slice_calls']!=2*q['completed_lifecycles']+sum(int(k)*v for k,v in interrupt.items()) or q['full_group_GEMMs']+q['sibling_hits']!=q['logical_slice_calls'] or q['input_pairs_checked']!=q['completed_lifecycles']+interrupt.get('2',0) or q['maximum_retained_sibling_bytes']>44040192:
                raise ValueError('Grouped actual full-GEMM/hit/lifecycle/44MB counters mismatch')
            if (q['sibling_hits']!=q['same_input_pairs'] or q['input_guard_misses']!=q['input_pairs_checked']-q['same_input_pairs']) if enabled else q['sibling_hits']!=0 or q['input_guard_misses']!=0 or q['maximum_retained_sibling_bytes']!=0:
                raise ValueError('Grouped actual same-X reuse or original control count mismatch')
            pairs=q['actual_input_pairs']
            if len(pairs)!=min(12,q['input_pairs_checked']) or any(x['same_input']!=(x['first']['input_identity']==x['second']['input_identity']) or x['first']['slice']!=[0,21504] or x['second']['slice']!=[21504,43008] for x in pairs):
                raise ValueError('Grouped actual input-identity sample mismatch')
            state=bound(path/f'rank{rank}.training-state.json')
            if len(state['parameter_names'])!=220 or len(state['tensors'])!=880:
                raise ValueError('Grouped original full adapter/Adam metadata coverage missing')
            if runtime.get('rank')!=rank or runtime.get('mode')!=arm or runtime.get('completed') is not True or runtime.get('endpoint_updates')!=6 or runtime.get('executed_SFT_source_sha256')!='2149ba52e102297516766c4d9fbbeb492a800bb400a3631c36109f8bb9e8241f' or runtime.get('source_sha256')!=plan['source_sha256'] or runtime.get('actual_UUID')!=launch['uuids'][rank].removeprefix('GPU-') or runtime.get('original_native_methods_restored') is not True or runtime.get('fresh_initial_and_final_NLL') is not False or witness.get('source_closure_exact') is not True or witness.get('outer_launch_sha256')!=meta.evidence(directory/'launch.json')['sha256'] or witness.get('outer_job_sha256')!=launch['job_sha256'] or witness.get('conflict_probes_blocked')!=7 or witness.get('duplicate_lease_acquisition') is not False:
                raise ValueError('Current layout actual rank source/UUID/lease mismatch')
            if init.get('initializer_only') is not True or init.get('seed')!=7 or init.get('managed_frozen_projections')!=410 or init.get('earned_full_state_proof')!=proof or init.get('no_additional_state_D2H') is not True or exports[rank].get('all_exported_Adam_steps')!=6 or exports[rank].get('adapter_count')!=220 or hashes.get(str(path/f'rank{rank}.training-state.json'))!=exports[rank].get('metadata_sha256'):
                raise ValueError('Current layout complete initializer/Adam export mismatch')
    return finish,links



def loader_pair_arm(data,arm,meta,jobs,qualification_time):
    """Declared atomic pair only; retain child scopes without outer-job fallback."""
    isolated=data.get('schema')=='sft31_isolated_cached6_performance_only_readout_v1'
    layout=data.get('schema')=='sft31_current_cached6_immutable_layout_performance_readout_v2'
    grouped=data.get('schema')=='sft31_current_grouped_forward_training_binding_performance_readout_v2'
    expected=QUEUE/('sft31_current_grouped_training_binding_pair_resume_20261009_v2' if grouped else 'sft31_current_cached6_layout_reuse_pair_resume_20261009_v1' if layout else 'sft31_row_only_cached6_isolated_perf_pair_resume_20261009_v1' if isolated else 'sft31_row_only_cached6_matched_pair_resume_20261009_v1')
    try:
        if data.get('schema') not in ('sft31_loader_only_matched_original_cached6_readout_v1','sft31_isolated_cached6_performance_only_readout_v1','sft31_current_cached6_immutable_layout_performance_readout_v2','sft31_current_grouped_forward_training_binding_performance_readout_v2') or arm not in ('control','candidate'):
            raise ValueError('Unrecognized atomic loader-pair schema/arm')
        binding=data['operation'];directory=Path(binding['job']);job=jobs.get(directory.name,{})
        if directory!=expected or job.get('status')!='completed' or not job.get('finish_utc') or job.get('gpus')!=list(range(6)):
            raise ValueError('Atomic loader-pair actual closed all-six job binding missing')
        value=data['arms'][arm];receipt=value['receipt'];path=directory/'worker'/arm/'receipt.json'
        link=meta.evidence(path)
        if not link or data.get('evidence_SHA256',{}).get(str(path))!=link['sha256'] or meta.load(path)!=receipt:
            raise ValueError('Atomic loader-pair child receipt/source SHA join missing')
        start,finish=instant(receipt.get('started_utc')),instant(receipt.get('finished_utc'))
        seconds=receipt.get('whole_child_wall_seconds');declared=data.get('whole_child_wall_seconds',{}).get(arm)
        if value.get('job')!=str(directory) or value.get('worker')!=str(path.parent) or receipt.get('mode')!=arm or receipt.get('exit_code')!=0:
            raise ValueError('Atomic loader-pair child arm/path/completion mismatch')
        if not start or not finish or not job.get('start_utc') or not job['start_utc']<=start<finish<=job['finish_utc']:
            raise ValueError('Atomic loader-pair actual child clocks outside outer receipt')
        if not finite(seconds) or seconds<=0 or seconds!=declared or (not isolated and not layout and not grouped and data.get('actual_whole_queue_wall',{}).get(arm)!=seconds):
            raise ValueError('Atomic loader-pair whole-child timing scope mismatch')
        board=receipt.get('complete_child_board_energy',{});warm=receipt.get('checkpoint_conditioning',{})
        if data.get('complete_child_board_energy',{}).get(arm)!=board or data.get('checkpoint_conditioning',{}).get(arm)!=warm:
            raise ValueError('Atomic loader-pair energy/conditioning receipt mismatch')
        loop=data['performance'][arm]
        if loop.get('updates')!=6 or loop.get('input_tokens')!=58910 or loop.get('target_tokens')!=2365:
            raise ValueError('Atomic loader-pair original6 denominator mismatch')
        eligible=data.get('performance_qualified') is True
        qt=instant(qualification_time)
        if qt and qt<job['finish_utc']:qt=None
        links=[link]
        if isolated or layout or grouped:
            cpu={}
            if grouped:
                qt,grouped_links=grouped_pair_binding(data,meta,job,qualification_time);links.extend(grouped_links)
            elif layout:
                qt,layout_links=layout_pair_binding(data,meta,job,qualification_time);links.extend(layout_links)
            else:
                cpu=jobs.get('sft31_row_only_cached6_isolated_perf_pair_CPU_readout_resume_20261009_v1',{})
                if cpu.get('kind')!='cpu' or cpu.get('status')!='completed' or cpu.get('gpus')!=[] or not qt or qt!=cpu.get('finish_utc'):
                    raise ValueError('Isolated pair actual CPU decision clock missing')
                links.insert(0,meta.evidence(RESEARCH/'sft31-row-only-cached6-isolated-perf-readout-resume-20261009-result-v3.json'))
                created=instant(data.get('created_utc'))
                if not created or not cpu['start_utc']<=created<=qt or qt<job['finish_utc']:
                    raise ValueError('Isolated pair readout clock outside actual CPU decision')
            if data.get('status')!=('ISOLATED_CURRENT_GROUPED_REUSE_PAIR_WITH_SCOPED_EARNED_PILOT_REUSE' if grouped else 'ISOLATED_CURRENT_LAYOUT_PAIR_WITH_SCOPED_EARNED_PILOT_REUSE' if layout else 'ISOLATED_COMPARABLE_PERFORMANCE_WITH_SCOPED_EARNED_PILOT_REUSE') or not eligible:
                raise ValueError('Isolated pair performance decision unrecognized')
            reuse=data['pilot_quality_reuse']
            if any(reuse.get(k) is not True for k in ('earned_old_pilot','scoped_reuse_supported','unchanged_source_protocol_initialization_and_Adam_export_contract_verified')) or reuse.get('fresh_pilot') is not False:
                raise ValueError('Isolated pair scoped earned-pilot reuse missing')
            if any(data.get(k) is not False for k in ('fresh_training_quality_qualified','numerical_qualified','broader_quality_qualified','automatic_promotion','physics_limit')) or data.get('equivalent_quality_observation') is not None:
                raise ValueError('Isolated pair unearned fresh or broader qualification')
            host=data['concurrent_host_work'];assessment=host['assessment']
            for declared_link in (host['evidence'],reuse['evidence']):
                actual_link=meta.evidence(declared_link['path'])
                if not actual_link or actual_link['sha256']!=declared_link.get('sha256'):
                    raise ValueError('Isolated pair isolation/pilot SHA join missing')
                links.append(actual_link)
            if meta.load(host['evidence']['path'])!=assessment or assessment.get('operation')!=binding or assessment.get('violations')!=[] or any(assessment.get(k) is not True for k in ('no_competing_GPU_jobs','no_competing_heavy_host_work','watcher_refresh_deferred','no_duration_subtraction')):
                raise ValueError('Isolated pair actual isolation assessment mismatch')
            for name in ('receipt.json','launch.json','job.json'):
                outer=directory/name;outer_link=meta.evidence(outer)
                if not outer_link or data['evidence_SHA256'].get(str(outer))!=outer_link['sha256']:
                    raise ValueError('Isolated pair outer receipt/source SHA join missing')
                links.append(outer_link)
            if meta.load(directory/'receipt.json')!=data['outer_pair_receipt'] or data['outer_pair_wall_seconds']!=data['outer_pair_receipt']['wall_seconds']:
                raise ValueError('Isolated pair outer receipt scope mismatch')
            protocol=data['original_protocol']
            if protocol.get('input_tokens')!=58910 or protocol.get('target_tokens')!=2365 or protocol['scope'].get('measured_batch_indices')!=list(range(6)) or len(protocol['scope'].get('batch_sha256',[]))!=6:
                raise ValueError('Isolated pair represented original6 protocol mismatch')
            if any(flag in receipt['command'] for flag in ('--quality-inputs','--quality-inputs-sha256')) or not finite(loop.get('seconds')) or loop['seconds']<=0 or not math.isclose(loop['input_tokens_per_second'],58910/loop['seconds'],rel_tol=1e-10):
                raise ValueError('Isolated pair loop/evaluation scope mismatch')
            links.extend(cpu.get('evidence',[]))
        metrics={k:loop.get(k) for k in ('input_tokens_per_second','mean_update_seconds','target_tokens_per_second','input_tokens_per_joule')}
        metrics.update(gpu_joules=loop.get('joules'),useful_mfu_pct=loop.get('estimated_mfu_pct_of_nominal_dense_bf16'),
                       job_seconds=seconds,whole_child_gpu_joules=board.get('joules'))
        sources={k:'performance.'+arm+'.'+k for k in loop if finite(loop[k])}
        sources.update(gpu_joules='performance.'+arm+'.joules',useful_mfu_pct='performance.'+arm+'.estimated_mfu_pct_of_nominal_dense_bf16',
                       job_seconds='arms.'+arm+'.receipt.whole_child_wall_seconds',whole_child_gpu_joules='arms.'+arm+'.receipt.complete_child_board_energy.joules')
        return dict(at=start,finish=finish,metrics=metrics,metric_sources=sources,evidence=links,qualification_utc=qt,
                    performance_eligible=eligible,whole_child_board_energy=board,checkpoint_conditioning=warm,
                    outer_pair_seconds=data.get('outer_pair_wall_seconds'),outer_pair_receipt=data.get('outer_pair_receipt'),
                    host_work=data.get('concurrent_host_work'),metric_units={'job_seconds':'whole child seconds','gpu_joules':'measured-loop GPU board J'},
                    scope='original6 warm-cache whole child',time_kind='Actual child launch inside one exclusive pair',
                    baseline_arm='control',pilot_quality_reuse=data.get('pilot_quality_reuse'),equivalent_quality_observation=data.get('equivalent_quality_observation'))
    except (KeyError,TypeError,ValueError) as error:
        meta.warnings.append(str(error)+': '+str(arm));return None



def raw_pilot_rejection(meta,cfg):
    """Typed saved-terminal quality decision; retained training measurement is separate."""
    try:
        prefix='sft31-current-raw-resident-retained-numerics-resume-20261009-common-native-'
        path=RESEARCH/(prefix+'pilot-result-v1.json');cpu=OUTPUT/'sft31_raw_saved_terminal_pilot_CPU_resume_20261009_v1/receipt.json';links=[]
        wanted={'result':dict(path=str(path),sha256='1f9ac8d217470086ecf0963fd52de4ccfa89232e2aeefeb7649cbf4c7fa73156'),'CPU_receipt':dict(path=str(cpu),sha256='ac122a99429a514118895abb60481291d38201b1ea0f7e036d667b079fb6e08e')}
        if cfg!=wanted:raise ValueError('Raw pilot catalog decision pin mismatch')
        def joined(ref):
            p=Path(ref['path'])
            if p.suffix=='.py':
                if p.stat().st_size>4*2**20:raise ValueError('Raw pilot CPU source bound exceeded')
                raw=p.read_bytes();meta.bytes_read+=len(raw);meta.links[str(p)]=dict(path=str(p),href=quote(os.path.relpath(p,OUTPUT),safe='/'),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),verification='Exact bounded CPU reader source bytes')
            link=meta.links.get(str(p)) if p.suffix=='.py' else meta.evidence(p)
            if not link or link['sha256']!=ref['sha256']:raise ValueError('Raw pilot decision source/SHA join missing')
            links.append(link);return None if p.suffix=='.py' else meta.load(p)
        pilot=joined(wanted['result']);receipt=joined(wanted['CPU_receipt']);admission=joined(receipt['admission']);review=joined(receipt['review']);joined(receipt['reader']);joined(review['preparation'])
        finish=instant(receipt.get('finished_utc'));start=instant(receipt.get('started_utc'))
        if receipt.get('exit_code')!=0 or receipt.get('timed_out') is not False or receipt.get('result')!=wanted['result'] or not start or not finish or not start<=instant(pilot.get('refresh_utc'))<=finish or finish!='2026-10-09T17:38:38.611647+00:00' or receipt.get('command')!=['/usr/bin/python3',str(RESEARCH/(prefix+'pilot-reader-v1.py')),'--run','--plan',receipt['admission']['path'],'--output',str(path)]:
            raise ValueError('Raw pilot actual closed CPU decision clock/command mismatch')
        if admission.get('root_admitted') is not True or admission.get('controlled_GPU_job_closed') is not True or admission.get('reader')!=receipt['reader'] or review.get('reader')!=receipt['reader'] or review.get('status')!='ROOT_METADATA_ONLY_COST_SOURCE_ADMISSION_PASS':raise ValueError('Raw pilot CPU source/admission mismatch')
        for ref in (receipt['admission'],review['preparation']):
            if pilot['evidence_SHA256'].get(ref['path'])!=ref['sha256']:raise ValueError('Raw pilot inherited declaration mismatch')
        plan=joined(admission['scorer_AP']);manifest=joined(admission['scorer_manifest']);directory=QUEUE/'sft31_raw_resident_saved_terminal_common_native_resume_20261009_v2'
        closed=joined(review['actual_closed_GPU_receipt']);launch=joined(dict(path=str(directory/'launch.json'),sha256=pilot['evidence_SHA256'][str(directory/'launch.json')]))
        if admission.get('job')!=str(directory) or review['actual_closed_GPU_receipt']['path']!=str(directory/'receipt.json') or closed.get('label')!=directory.name or closed.get('exit_code')!=0 or closed.get('reason')!='completed' or closed.get('timed_out') is not False or closed.get('gpus')!=list(range(6)) or not instant(closed.get('finished_utc'))<=start or launch.get('job_sha256')!=admission['scorer_manifest']['sha256'] or launch.get('source_sha256')!=manifest.get('source_sha256') or manifest.get('source_sha256')!={**plan['source_sha256'],admission['scorer_AP']['path']:admission['scorer_AP']['sha256']}:
            raise ValueError('Raw pilot actual closed scorer/source binding mismatch')
        if pilot.get('schema')!='raw_resident_terminal_common_native_pilot_v1' or pilot.get('status')!='PILOT_POINT_NONINFERIORITY_FAILED' or pilot.get('actual_source_lease_cleanup_and_220_copy_join_passed') is not True or pilot.get('point_pass') is not False or pilot.get('upper95_pass') is not False or pilot.get('training_updates_during_scoring')!=0 or plan.get('endpoint_updates')!={'control':0,'candidate':0} or pilot.get('terminal_adapters')!=plan.get('terminal_adapters'):
            raise ValueError('Unrecognized actual raw terminal pilot rejection')
        if any(pilot.get(k) is not False for k in ('fresh_pilot_training_quality_qualified','numerical_qualified','broader_quality_qualified','performance_qualified','automatic_promotion','hardware_limit','sustained_stability_qualified')) or pilot.get('time_to_equivalent_quality') is not None:raise ValueError('Unearned raw pilot qualification or equivalent quality')
        original=RESEARCH/'sft31-current-raw-resident-original6-training-readout-resume-20261009-result-v1.json'
        if pilot.get('original_training_state_join')!=dict(path=str(original),sha256='ad75b1c7a077f1183ffd857217a86d880bcaebdddc805e09c804fd5a1a101168'):raise ValueError('Raw pilot original pair identity mismatch')
        joined(pilot['original_training_state_join']);delta=pilot['point_delta_nats_per_target_token'];upper=pilot['bootstrap']['upper95_nats_per_token'];margin=pilot['margin_nats_per_target_token'];policy=plan['quality_policy']
        if margin!=.01 or policy.get('margin_nats_per_token')!=margin or policy.get('samples')!=10000 or policy.get('seed')!=7 or pilot['bootstrap'].get('draws')!=10000 or pilot['bootstrap'].get('seed')!=7 or not finite(delta) or not finite(upper) or not delta>margin or not upper>margin or not math.isclose(pilot['scores']['candidate']['nll']-pilot['scores']['control']['nll'],delta,rel_tol=1e-12):raise ValueError('Raw pilot original margin/point/bootstrap decision mismatch')
        return dict(independent_decision_utc=finish,independent_decision_status=pilot['status'],point_delta_nats_per_target_token=delta,upper95_nats_per_target_token=upper,margin_nats_per_target_token=margin,evidence=links,note='Candidate rejected by fresh terminal common-native pilot: NLL delta +0.019481 nats/token, upper95 +0.021517; original margin0.01. Measured provisional speed retained; no time-to-equivalent-quality or numerical promotion.')
    except (KeyError,TypeError,ValueError) as error:
        meta.warnings.append(str(error)+': raw pilot rejection');return None


def raw_provisional_pair_arm(data,arm,meta,jobs):
    """Exact closed original6 observation; quality and source arithmetic stay pending."""
    try:
        path=RESEARCH/'sft31-current-raw-resident-original6-training-resume-20261009-provisional-closed-observation-v1.json'
        directory=QUEUE/'sft31_current_raw_resident_original6_training_pair_resume_20261009_v1';job=jobs.get(directory.name,{})
        if data.get('schema')!='raw_resident_original6_provisional_closed_observation_v1' or data.get('status')!='COMPLETE_SIX_UPDATE_PAIR_PROVISIONAL_GRADIENT_QUALITY_QUALIFICATION_PENDING' or arm not in ('control','candidate') or data.get('recipe')!='large_sft' or meta.evidence(path)['sha256']!='218cf66a8b20bbac0871d32b98c2a66cbac70e3b5e6198bcda95056ed1159959' or meta.load(path)!=data:
            raise ValueError('Unrecognized pinned raw original6 provisional observation')
        if any(data.get(k) is not False for k in ('numerical_qualified','pilot_training_quality_qualified','broader_quality_qualified','performance_qualified','performance_promotion','hardware_limit')) or any(data.get(k) is not None for k in ('equivalent_quality_observation','DRAM_bandwidth','PCIe_bandwidth','hours_long_stability')):
            raise ValueError('Unearned raw observation qualification, bandwidth or stability')
        links=[meta.evidence(path)]
        def joined(ref,expected):
            if ref.get('path')!=str(expected) or not (link:=meta.evidence(expected)) or link['sha256']!=ref.get('sha256'):
                raise ValueError('Raw provisional metadata path/SHA join missing')
            links.append(link);return meta.load(expected)
        launch=joined(data['outer_launch'],directory/'launch.json');outer=joined(data['outer_receipt'],directory/'receipt.json');summary=joined(data['summary'],directory/'worker/result.json')
        ap=RESEARCH/'sft31-current-raw-resident-original6-training-resume-20261009-admitted-plan-v1.json';plan=joined(data['admission'],ap)
        manifest=joined(data['manifest'],RESEARCH/'sft31-current-raw-resident-original6-training-resume-20261009-manifest-admitted-v1.json')
        if job.get('status')!='completed' or job.get('gpus')!=list(range(6)) or outer.get('exit_code')!=0 or outer.get('timed_out') is not False or instant(outer.get('finished_utc'))!=job.get('finish_utc') or instant(data.get('outer_closed_utc'))!=job['finish_utc'] or data.get('actual_outer_pair_seconds')!=outer.get('wall_seconds'):
            raise ValueError('Raw observation needs actual closed exclusive all-six receipt')
        if manifest.get('label')!=directory.name or manifest.get('gpus')!=list(range(6)) or manifest.get('diagnostic_timing') is not False or launch.get('job_sha256')!=data['manifest']['sha256'] or launch.get('source_sha256')!=manifest.get('source_sha256') or manifest.get('source_sha256')!={**plan['source_sha256'],str(ap):data['admission']['sha256']} or plan.get('endpoint_updates')!={'control':6,'candidate':6} or plan['worker_arguments_by_arm']['control']!=plan['worker_arguments_by_arm']['candidate'] or not plan['grouped_forward_reuse']['both_arms']:
            raise ValueError('Raw original6 source/allocation/workload closure mismatch')
        matching=data['matching_scope']
        if any(matching.get(k)!=v for k,v in dict(updates=6,input_tokens=58910,target_tokens=2365,all6_exclusive=True,useful_work_FLOPs=7229557560377344,nominal_dense_BF16_TF_per_second=1124.1).items()) or len(matching.get('batch_sha256',[]))!=6:
            raise ValueError('Raw original6 comparable denominator missing')
        receipts={x['mode']:x for x in summary['arm_receipts']};selected={}
        for name in ('control','candidate'):
            value=data['arms'][name];worker=directory/'worker'/name;receipt=joined(value['child_receipt'],worker/'receipt.json');result=joined(value['result'],worker/'result.json');loop=data['performance'][name]
            start,finish=instant(receipt.get('started_utc')),instant(receipt.get('finished_utc'));seconds=receipt.get('whole_child_wall_seconds')
            command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',str(RESEARCH/'sft31-current-raw-resident-original6-training-resume-20261009-entry-v1.py'),'--run','--plan',str(ap),'--mode',name,'--output',str(worker)]
            if value.get('job')!=str(directory) or receipt!=receipts.get(name) or receipt.get('mode')!=name or receipt.get('exit_code')!=0 or receipt.get('command')!=command or receipt.get('plan_SHA256')!=data['admission']['sha256'] or not start or not finish or not job['start_utc']<=start<finish<=job['finish_utc'] or start!=instant(value.get('actual_child_launch_utc')) or finish!=instant(value.get('actual_child_finished_utc')) or not finite(seconds) or seconds<=0 or seconds!=value.get('whole_child_wall_seconds'):
                raise ValueError('Raw actual child receipt/source/clocks/scope mismatch')
            scope=result['measurement_scope'];ranks=result['per_rank']
            if result.get('diagnostic_timing') is not False or result.get('world_size')!=6 or result.get('uuids')!=plan['GPU_UUIDs'] or result.get('measured_loop')!=loop or {x['rank'] for x in ranks}!=set(range(6)) or scope.get('batch_sha256')!=matching['batch_sha256'] or scope.get('measured_batch_indices')!=list(range(6)) or scope.get('objective')!=matching['objective']:
                raise ValueError('Raw actual complete six-update result binding mismatch')
            for rank in ranks:
                measured=[x for x in rank['rows'] if not x['warmup']]
                if len(measured)!=6 or [x['repetition'] for x in measured]!=list(range(1,7)) or [x['optimizer_step'] for x in measured]!=list(range(1,7)) or [x['batch_sha256'] for x in measured]!=matching['batch_sha256']:
                    raise ValueError('Raw genuine six learner updates missing')
            if any(loop.get(k)!=v for k,v in dict(updates=6,input_tokens=58910,target_tokens=2365,useful_model_training_flops_estimate_total=7229557560377344).items()) or not finite(loop.get('seconds')) or loop['seconds']<=0 or not math.isclose(loop['input_tokens_per_second'],58910/loop['seconds'],rel_tol=1e-10) or not math.isclose(loop['estimated_mfu_pct_of_nominal_dense_bf16'],7229557560377344/loop['seconds']/1e12/1124.1*100,rel_tol=1e-10):
                raise ValueError('Raw loop rate/useful work scope mismatch')
            selected[name]=(start,finish,seconds,receipt,loop)
        start,finish,seconds,receipt,loop=selected[arm];board=receipt['complete_child_board_energy']
        metrics={k:loop.get(k) for k in ('input_tokens_per_second','mean_update_seconds','target_tokens_per_second','input_tokens_per_joule')}
        metrics.update(gpu_joules=loop.get('joules'),useful_mfu_pct=loop.get('estimated_mfu_pct_of_nominal_dense_bf16'),job_seconds=seconds,whole_child_gpu_joules=board.get('joules'))
        sources={k:'performance.'+arm+'.'+k for k in loop if finite(loop[k])};sources.update(gpu_joules='performance.'+arm+'.joules',useful_mfu_pct='performance.'+arm+'.estimated_mfu_pct_of_nominal_dense_bf16',job_seconds='arms.'+arm+'.whole_child_wall_seconds')
        return dict(at=start,finish=finish,metrics=metrics,metric_sources=sources,evidence=links,qualification_utc=None,performance_eligible=False,whole_child_board_energy=board,checkpoint_conditioning=receipt.get('checkpoint_conditioning'),outer_pair_seconds=outer['wall_seconds'],outer_pair_receipt=outer,host_work=None,metric_units={'job_seconds':'whole child seconds','gpu_joules':'measured-loop GPU board J'},scope='original6 warm-cache whole child',time_kind='Actual child launch; provisional quality pending',baseline_arm='control',pilot_quality_reuse=None,equivalent_quality_observation=None)
    except (KeyError,TypeError,ValueError) as error:
        meta.warnings.append(str(error)+': raw provisional '+str(arm));return None


def fp8_operation_pair(data,meta,jobs):
    """Retain the declared rejected operation screen; never a training metric."""
    try:
        if data.get('status')!='EAGER_FP8_CANDIDATE_REJECTED_SLOWER_AND_ORIGINAL_POLICY_FAILED':
            raise ValueError('Unrecognized FP8 operation decision')
        directory=Path(data['evidence']['job.json']['path']).parent;job=jobs.get(directory.name,{})
        measured=data['measurement'];qual=data['qualification'];links=[]
        if job.get('status')!='completed' or job.get('gpus')!=[1] or measured.get('physical_GPU')!=1 or not job.get('finish_utc'):
            raise ValueError('Actual closed GPU1 FP8 operation binding missing')
        for name in ('job.json','launch.json','receipt.json','worker/screen-result.json'):
            declared=data['evidence'][name];path=directory/name;link=meta.evidence(path)
            if declared.get('path')!=str(path) or not link or declared.get('sha256')!=link['sha256']:
                raise ValueError('FP8 operation metadata SHA/path join missing')
            links.append(link)
        native=data['native_fixture_provenance'];native_link=meta.evidence(native['path'])
        if not native_link or native.get('sha256')!=native_link['sha256']:
            raise ValueError('Actual native fixture readout SHA join missing')
        values={arm:measured[field] for arm,field in (('control','native_wall_ms'),('candidate','candidate_wall_ms'))}
        at=instant(data.get('completed_UTC'));decision=instant(data.get('created_utc'))
        if at!=job['finish_utc'] or not decision or decision<at or not all(finite(v) and v>0 for v in values.values()):
            raise ValueError('FP8 operation actual clocks/measurements missing')
        if not measured.get('allocation_inclusive') is True or not measured.get('dynamic_quantization_included') is True:
            raise ValueError('FP8 operation complete-cost scope missing')
        if any(qual.get(k) is not False for k in ('numerical','pilot_training_quality','broader_quality')) or data['arithmetic_discrepancy'].get('original_policy_unchanged') is not True or values['candidate']<=values['control']:
            raise ValueError('FP8 operation declared rejection/qualification inconsistent')
        return dict(at=at,decision_utc=decision,values=values,job=job,evidence=[*links,native_link],measurement_scope=measured['scope'])
    except (KeyError,TypeError,ValueError) as error:
        meta.warnings.append(str(error)+': FP8 operation screen');return None


def placement_observation(data,meta,jobs):
    """A closed original-six placement observation earns no comparison or quality."""
    try:
        cohort='large_SFT_fixed_hardware_aware_rank_placement_v1'
        recovered=data.get('schema')=='sft31_current_placement_original6_CPU_recovered_postcheck_closed_observation_v1'
        expected_status='ACTUAL_PLACEMENT_ORIGINAL6_CPU_RECOVERED_POSTCHECK_CLOSED_PROVISIONAL' if recovered else 'ACTUAL_PLACEMENT_ORIGINAL6_CLOSED_PROVISIONAL'
        if (not recovered and data.get('schema')!='sft31_current_placement_original6_closed_observation_v1') or data.get('status')!=expected_status or data.get('cohort')!=cohort:
            raise ValueError('Unrecognized closed placement observation')
        directory=Path(data['arms']['candidate']['job']);job=jobs.get(directory.name,{})
        if directory.parent!=QUEUE or job.get('status')!=('failed' if recovered else 'completed') or job.get('exit_code')!=(1 if recovered else 0) or job.get('gpus')!=list(range(6)):
            raise ValueError('Placement successful original-six C0 required; failed jobs remain activities')
        at=instant(data['measurement_closed_utc']);created=instant(data['created_utc'])
        if not at or at!=job.get('finish_utc') or not created or created<at:
            raise ValueError('Placement actual completed UTC missing or stale')
        verification=data['placement_verification'];closed=data['closure_verified']
        if verification.get('numerical_cohort')!=cohort or verification.get('genuine_updates')!=6 or verification.get('verified_rank_rows')!=42 or any(verification.get(k) is not True for k in ('all42_rank_rows_verified','global_batch_normalization_preserved','global_batch_SHA_order_preserved','initializer_checkpoint_Adam_preserved')):
            raise ValueError('Placement original global workload and all42 witnesses required')
        if any(closed.get(k) is not True for k in ('source_archive','runtime','finite','leases_released')) or closed.get('finite_payload_passes')!=1 or closed.get('finite_payload_bytes')!=351104240 or closed.get('finite_tensor_count')!=1320 or closed.get('all_Adam_steps')!=6:
            raise ValueError('Placement source/runtime/released-lease/one-pass Adam6 closure required')
        if any(data.get(k) is not False for k in ('training_quality_qualified','performance_qualified','throughput_comparable','hardware_limit_reached','sustained_target_reached')) or not data['qualification'] or any(v is not False for v in data['qualification'].values()):
            raise ValueError('Placement qualification and matching-control comparison remain held')
        if any(data.get(k) is not None for k in ('DRAM_bandwidth','PCIe_bandwidth','P2P_bandwidth')):
            raise ValueError('Placement bandwidth is unmeasured, not inferred')
        links=[]
        for name in ('runtime_closure','fresh_tensor_integrity','finite_gate','source_archive_closure','root_actual_admission','root_runtime_review','queue_receipt','released_lease_receipt','placement_policy'):
            reference=data[name];path=Path(reference['path']);link=meta.evidence(path)
            if path.suffix!='.json' or not link or link['sha256']!=reference['sha256'] or link['bytes']!=reference['bytes']:
                raise ValueError('Placement exact closed metadata identity missing: '+name)
            links.append(link)
        if data['queue_receipt']['path']!=str(directory/'receipt.json'):
            raise ValueError('Placement queue receipt path mismatch')
        receipt=meta.load(directory/'receipt.json');launch=meta.load(directory/'launch.json')
        uuids=verification['policy_UUIDs']
        if len(uuids)!=6 or len(set(uuids))!=6 or launch.get('uuids')!=uuids or receipt.get('exit_code')!=(1 if recovered else 0) or receipt.get('timed_out') is not False or receipt.get('resource_violation') or instant(receipt.get('finished_utc'))!=at:
            raise ValueError('Placement exact six UUID policy/C0 receipt join missing')
        if recovered:
            prefix='sft31-current-placement-postcheck-recovery-resume-20261011-'
            label='sft31_current_hardware_aware_placement_original6_resume_20261011_v1'
            scope='configured_sampled_queue_enforcement_no_reported_violation_peaks_coverage_fit_unknown_v1'
            reader_pin=dict(path=str(RESEARCH/(prefix+'reader-v1.py')),bytes=17429,sha256='fc0e8f51e152918b6bd54f9bbaeeb7b6743e1e2a937c2210b85e0807eae3a70d')
            queue_pin=dict(path=str(RESEARCH.parent/'gpu_queue.py'),bytes=25281,sha256='f5d6904ef14ab0d935f4ebe6e3674ab5caea5e24f993284a5d4eeace9e77dc06')
            refs={name:data[name] for name in ('postcheck_recovery','postcheck_recovery_review','recovery_reader_review','child_receipt')}
            expected={
                'postcheck_recovery':(RESEARCH/(prefix+'proof-v1.json'),27755,'fb9bfe0b2dff4f0545dd5149fbd9e658a827a76edf5f0ef3a33dff00912203ce'),
                'postcheck_recovery_review':(RESEARCH/(prefix+'validator-independent-review-v1.json'),23379,'d8c897748e0a978a089478dc727a84e3115fc3832a3ffcdd88f2a34470948257'),
                'recovery_reader_review':(RESEARCH/(prefix+'reader-independent-review-v1.json'),30999,'d61da3efaba0c2f2e2919de11ce27c9e80b6e2b4e9f026c745d93d77f35ea9c0'),
                'child_receipt':(directory/'worker/candidate/receipt.json',2457,'05136e4c88649c903e710159ce7ceebe4086172e80b3414f041b7c190d5603f2')}
            actual={
                'source_archive_closure':('source-closure',351659,'4b442b42dd1b8ab1feb9b00286aa8ee080cc6eaf50983fea40ccea202c52ee2a'),
                'runtime_closure':('runtime-closure',96284,'a1690270dd73b4bd1dcd225443458236a025597f0a71b346627e8cd046d2ce86'),
                'finite_gate':('finite-gate',6180,'b2cb099c88e53c8160ccd514e69a4fd1cbf83cab616d67b15ae4d1110c969fad'),
                'fresh_tensor_integrity':('finite-closure',1266109,'a4232f9f8ce48a47874adc1eb660502518fe27feca7cd2dd4d6dfcb14cefd2c1'),
                'root_runtime_review':('root-review',7570,'3b8144f26272aef2a9718e84fffb2785ed5f250116c2a0b6333957c5bdd24434')}
            if any(data[name]!=dict(path=str(RESEARCH/(prefix+'reader-'+suffix+'-v1.json')),bytes=size,sha256=digest) for name,(suffix,size,digest) in actual.items()):
                raise ValueError('Only the exact separately permitted completed recovery readout is eligible')
            if directory.name!=label or data.get('CPU_recovered_postcheck') is not True or data.get('outer_C0_failed_immutable') is not True or data.get('original_outer_exit_code')!=1 or data.get('child_exit_code')!=0 or data.get('resource_scope')!=scope or any(data.get(k) is not None for k in ('peak_resource_observations','sensor_coverage')) or any(data.get(k) is not False for k in ('fit_qualified','recovered_timing_qualified')):
                raise ValueError('One exact CPU-recovered postcheck; observed resource peaks, coverage and fit remain unknown')
            if data['queue_receipt']!=dict(path=str(directory/'receipt.json'),bytes=1006,sha256='dbbba0c7bd46304f734f3a4ea7cd756fb9a27ef470505a5bc533627f53ee238d') or receipt.get('reason')!='completed':
                raise ValueError('Only the immutable known failed outer receipt may be recovered')
            for name,reference in refs.items():
                path=Path(reference['path']);link=meta.evidence(path)
                if name in expected and reference!=dict(zip(('path','bytes','sha256'),(str(expected[name][0]),*expected[name][1:]))) or name=='recovery_reader_review' and path!=RESEARCH/(prefix+'reader-independent-review-v1.json') or not link or any(link[k]!=reference[k] for k in ('bytes','sha256')):
                    raise ValueError('Exact recovered postcheck evidence missing: '+name)
                links.append(link)
            recovery=meta.load(refs['postcheck_recovery']['path']);validator_review=meta.load(refs['postcheck_recovery_review']['path']);reader_review=meta.load(refs['recovery_reader_review']['path']);child=meta.load(refs['child_receipt']['path'])
            root=meta.load(data['root_runtime_review']['path']);runtime=meta.load(data['runtime_closure']['path']);archive=meta.load(data['source_archive_closure']['path']);gate=meta.load(data['finite_gate']['path']);tensor=meta.load(data['fresh_tensor_integrity']['path']);lease=meta.load(data['released_lease_receipt']['path']);policy=meta.load(data['placement_policy']['path']);admission=meta.load(data['root_actual_admission']['path'])
            if any(type(record) is not dict for record in (recovery,validator_review,reader_review,child,root,runtime,archive,gate,tensor,lease,policy,admission)):
                raise ValueError('Every recovered postcheck evidence record must be an object')
            flags=('passed','packing_postcheck_recovery_passed','outer_C0_failed_immutable','child_metadata_original6_counts_and_cleanup_passed','all42_selected_example_and_global_objective_witnesses_passed','whole_verifier_inverse_only_rank_length_lookup','all_other_original_verifier_predicates_retained')
            if recovery.get('schema')!='exact_placement_failed_outer_postcheck_CPU_recovery_v1' or recovery.get('job_label')!=label or any(recovery.get(k) is not True for k in flags) or recovery.get('outer_exit_code')!=1 or recovery.get('child_exit_code')!=0 or recovery.get('original_failure_reproduced')!='Exact varying-length packing volume and every fill restoration' or child.get('exit_code')!=0 or child.get('timed_out') or child.get('mode')!='candidate':
                raise ValueError('Exact independently revalidated failed-parent/clean-child contract required')
            if any(not r.get('source_review_passed') or r.get('blockers') for r in (validator_review,reader_review)) or validator_review['evidence'][refs['postcheck_recovery']['path']]!=refs['postcheck_recovery'] or reader_review['reviewed_source_sha256'].get(reader_pin['path'])!=reader_pin['sha256']:
                raise ValueError('Published independent validator and exact recovery reader source maps required')
            if any(root.get(k) is not True for k in ('source_review_passed','root_authorized_after_C0','leases_released','exact_failed_outer_postcheck_recovery_authorized','sampled_resource_recovery_authorized')) or root.get('reader')!=reader_pin or root.get('job_label')!=label or root.get('recovery_resource_scope')!=scope or root.get('queue_source_provider')!=queue_pin or root.get('postcheck_recovery')!=refs['postcheck_recovery'] or root.get('postcheck_recovery_review')!=refs['postcheck_recovery_review'] or root.get('independent_reader_review')!=refs['recovery_reader_review'] or data['released_lease_receipt']!=data['root_runtime_review']:
                raise ValueError('Complete root permit and separately acknowledged sampled-enforcement recovery scope required')
            snapshot=lease['lease_aware_snapshot']
            if lease!=root or any(root.get(k) is not None for k in ('observed_peak_tree_RSS_bytes','observed_peak_board_increment_MiB','sensor_coverage')) or any(root.get(k) is not False for k in ('fit_qualified','recovered_timing_qualified')) or snapshot.get('paused') is not False or snapshot.get('sensing_error') is not None or any(snapshot.get(k)!=[] for k in ('running','pending','orphaned_jobs')) or any(snapshot['availability'].get(str(i))!=['free',False] for i in range(6)) or uuids!=[g['UUID'] for g in policy['GPUs']] or recovery['evidence'].get(data['placement_policy']['path'])!=data['placement_policy']:
                raise ValueError('Exact policy UUIDs and fresh all-six released lease evidence required')
            if not admission.get('passed') or admission.get('AP')!=root.get('GPU_AP') or admission.get('MF')!=root.get('GPU_MF') or child.get('plan_SHA256')!=root['GPU_AP']['sha256'] or archive.get('AP')!=root['GPU_AP'] or archive.get('MF')!=root['GPU_MF'] or archive.get('actual_receipt')!=data['queue_receipt'] or not archive.get('passed') or not archive.get('current_and_archived_sources_closed') or archive.get('schema')!='root_actual_training_source_archive_closure_v1':
                raise ValueError('Unchanged actual admission and fresh complete current/archive source closure required')
            if any(root[key]!=recovery['evidence'].get(root[key]['path']) for key in ('GPU_AP','GPU_MF')) or any(r.get('executed_training_source_sha256')!='76e8496828b1a8efb177abf887457e15e738f8f64f5fa0a15696d9dc3dd50c47' or r.get('numerical_cohort')!=cohort for r in (archive,runtime)):
                raise ValueError('Exact executed placement tensor source and unchanged admitted AP/MF required')
            if any(runtime.get(k) is not True for k in ('combined_source_and_runtime_closure_passed','packing_fusion_fill_all6_passed','P2_runtime_order_all6_passed','placement_all42_rank_rows_verified','original_outer_C0_failed')) or runtime.get('actual_source_archive')!=data['source_archive_closure'] or runtime.get('exact_postcheck_recovery')!=refs['postcheck_recovery'] or runtime.get('resource_scope')!=scope or runtime.get('peak_resource_observations') is not None or runtime.get('sensor_coverage') is not None or runtime.get('fit_qualified') is not False or runtime.get('recovered_timing_qualified') is not False or len(runtime['per_rank'])!=6 or sorted(r['rank'] for r in runtime['per_rank'])!=list(range(6)) or any(r['actual_updates']!=6 or r['layer']['slot_epochs_at_close']!=[617,210] for r in runtime['per_rank']):
                raise ValueError('Complete recovered all-six runtime and unknown-fit scope required')
            if runtime.get('actual_original_batch_indices')!=list(range(6)) or runtime.get('source_runtime_counts_and_cleanup_passed') is not True or any(any(r['layer'].get(k)!=v for k,v in dict(layer_entries=840,private_VJPs=4900,raw_gathers=827).items()) for r in runtime['per_rank']) or any(data['performance']['candidate'].get(k)!=runtime['measured_loop'].get(k) for k in ('updates','seconds','input_tokens','target_tokens','useful_model_training_flops_estimate_total','joules','board_energy')):
                raise ValueError('Exact seven-pass/all-six counts, ordered original batches and runtime-measured interval required')
            for record in (gate,tensor):
                if record.get('actual_source_runtime')!=data['runtime_closure'] or record.get('actual_productive_updates')!=6 or record.get('logical_payload_bytes')!=351104240 or record.get('single_full_payload_pass') is not True or record.get('all1320_Adam_step_scalars_exactly6') is not True or record.get('original_outer_C0_failed') is not True or record.get('exact_postcheck_recovery')!=refs['postcheck_recovery'] or record.get('fit_qualified') is not False or not record.get('qualification') or any(v is not False for v in record['qualification'].values()):
                    raise ValueError('Exactly one complete Adam6 finite closure bound to the recovered runtime required')
            if gate.get('tensor_integrity_passed') is not True or gate.get('actual_source_archive')!=data['source_archive_closure'] or tensor.get('source_reader')!=reader_pin:
                raise ValueError('Tiny finite-return gate and full independently read terminal report both required')
            links.append(dict(queue_pin,href=quote(os.path.relpath(queue_pin['path'],OUTPUT),safe='/'),verification='Exact source pin carried by reviewed root permit; builder does not read source bytes'))
        loop=data['performance']['candidate'];seconds=loop['seconds'];board=loop['board_energy']
        fixed=dict(updates=6,input_tokens=58910,target_tokens=2365,useful_model_training_flops_estimate_total=7229557560377344)
        if any(loop.get(k)!=v for k,v in fixed.items()) or not finite(seconds) or seconds<=0:
            raise ValueError('Placement fixed original-six useful work required')
        rates=dict(input_tokens_per_second=58910/seconds,target_tokens_per_second=2365/seconds,mean_update_seconds=seconds/6,estimated_mfu_pct_of_nominal_dense_bf16=100*fixed['useful_model_training_flops_estimate_total']/(seconds*1124.1e12))
        if data.get('nominal_dense_BF16_TFLOPs')!=1124.1 or any(not finite(loop.get(k)) or not math.isclose(loop[k],v,rel_tol=1e-10) for k,v in rates.items()):
            raise ValueError('Placement productive throughput and fixed1124.1 useful-MFU denominator mismatch')
        start,end=loop['start_monotonic_ns'],loop['end_monotonic_ns'];joules=loop['joules']
        if not all(isinstance(v,int) and not isinstance(v,bool) for v in (start,end)) or end<=start or not math.isclose(seconds,(end-start)/1e9,rel_tol=1e-10) or board.get('start_monotonic_ns')!=start or board.get('end_monotonic_ns')!=end or board.get('errors')!=[] or not finite(joules) or joules<=0:
            raise ValueError('Placement productive and six-board energy timestamps must match')
        if any(not finite(board.get(k)) or not math.isclose(board[k],v,rel_tol=1e-10) for k,v in dict(seconds=seconds,joules=joules,mean_gpu_board_watts=joules/seconds).items()) or set(board['per_gpu'])!=set(uuids):
            raise ValueError('Placement complete six-board common energy interval required')
        for row in board['per_gpu'].values():
            if row.get('coverage_fraction')!=1 or not finite(row.get('covered_seconds')) or not math.isclose(row['covered_seconds'],seconds,rel_tol=1e-9) or not finite(row.get('covered_joules')) or row['covered_joules']<0:
                raise ValueError('Placement all-six sampled energy coverage missing')
        if not math.isclose(sum(r['covered_joules'] for r in board['per_gpu'].values()),joules,rel_tol=1e-9):
            raise ValueError('Placement six-board energy total mismatch')
        metrics={k:loop[k] for k in ('input_tokens_per_second','target_tokens_per_second','mean_update_seconds')}
        metrics.update(useful_mfu_pct=loop['estimated_mfu_pct_of_nominal_dense_bf16'],gpu_joules=joules,input_tokens_per_joule=58910/joules)
        return dict(at=at,cohort=cohort,label=directory.name,metrics=metrics,evidence=links,scope=loop['scope'],CPU_recovered_postcheck=recovered)
    except (AttributeError,KeyError,TypeError,ValueError) as error:
        meta.warnings.append(str(error)+': placement observation');return None


def collect():
    meta=Metadata();now=datetime.now(timezone.utc).isoformat();state=meta.load(STATE) or {};catalog=meta.load(CATALOG) or {};events=[];activities=[];jobs={};output_times={}
    queue_status=meta.load(QUEUE_STATUS) or {};dispatch=meta.load(DISPATCH) or {}
    for directory in sorted(QUEUE.iterdir()) if QUEUE.exists() else []:
        if not directory.is_dir():continue
        manifest=meta.load(directory/'job.json');launch=meta.load(directory/'launch.json') if (directory/'launch.json').exists() else None
        if not manifest or not launch:continue
        receipt=meta.load(directory/'receipt.json') if (directory/'receipt.json').exists() else None
        start=instant(launch.get('started_utc'));finish=instant((receipt or {}).get('finished_utc'));kind=manifest.get('kind');panel=recipe(directory.name,manifest.get('decision',''))
        if not start:meta.warnings.append('Actual launch timestamp missing: '+directory.name);continue
        cmd=manifest.get('command',[])
        if kind=='cpu' and finish and receipt.get('exit_code')==0:
            for i,arg in enumerate(cmd[:-1]):
                if arg=='--output' and '{output}' not in cmd[i+1]:output_times[str(Path(cmd[i+1]).resolve())]=finish
        links=[meta.evidence(directory/n) for n in ('job.json','launch.json','receipt.json') if (directory/n).exists()]
        resource_failure=bool((receipt or {}).get('resource_violation')) or (receipt or {}).get('reason') in ('gpu_memory_limit','host_memory_limit','cpu_limit','resource_limit')
        row=dict(id=directory.name,label=directory.name,recipe=panel,start_utc=start,finish_utc=finish,gpus=manifest.get('gpus',[]),cpu_threads=manifest.get('cpu_threads'),kind=kind,
            status='running' if not receipt else 'failed' if receipt.get('exit_code') or receipt.get('timed_out') or resource_failure else 'completed',exit_code=(receipt or {}).get('exit_code'),wall_seconds=(receipt or {}).get('wall_seconds'),resource_failure=resource_failure,closure_reason=(receipt or {}).get('reason'),decision=manifest.get('decision',''),evidence=[x for x in links if x])
        activities.append(row);jobs[directory.name]=row
        if panel and kind!='cpu':events.append(dict(id='launch:'+directory.name,recipe=panel,label=directory.name,at_utc=finish or start,time_kind='Actual queue receipt' if finish else 'Actual queue launch',cohort_id=None,scope='GPU experiment',status=row['status'],qualification=dict(numerical=False,pilot=False,broader=False),metrics={},evidence=row['evidence'],run_labels=[directory.name],note='Process closure alone does not establish arithmetic or training quality. '+('Admission resource failure: '+str(row['closure_reason'])+'. ' if resource_failure else '')+row['decision']))
    def point(panel,label,cohort,at,metrics,evidence,status='provisional',qualification=None,note='',scope='training loop',run_labels=(),qualification_utc=None,primary=None,metric_sources=None):
        at=instant(at)
        if not at:return None
        row=dict(id=hashlib.sha256((panel+label+cohort+scope).encode()).hexdigest()[:18],recipe=panel,label=label,at_utc=at,time_kind='Actual measurement launch' if run_labels else 'Actual readout event',cohort_id=hashlib.sha256((panel+cohort).encode()).hexdigest()[:14],cohort_label=cohort,scope=scope,status=status,
            qualification=qualification or dict(numerical=False,pilot=False,broader=False),qualification_utc=instant(qualification_utc),metrics={k:v for k,v in metrics.items() if finite(v)},primary_metric=primary or ('input_tokens_per_second' if panel.endswith('sft') else 'job_seconds'),metric_sources=metric_sources or {},note=note,evidence=[x for x in evidence if x],run_labels=list(run_labels))
        events.append(row);return row
    # Historical aggregates retain their original cohort fingerprints and limited checks.
    for filename in ('metrics.json','short-screens.json'):
        data=meta.load(OUTPUT/filename,large=True) or {}
        for r in data.get('runs',data.get('records',[])):
            label=r['label'];panel=recipe(label,str(r.get('cohort',{})))
            if not panel:continue
            c=r.get('cohort_id',r.get('cohort_sha256',str(r.get('cohort'))));overall=r.get('overall',r)
            metrics={k:overall.get(k) for k in ('input_tokens_per_second','joules_per_input_token','useful_mfu_pct')};metrics['input_tokens_per_second']=overall.get('input_tokens_per_second',r.get('loop_tokens_per_second'));metrics['job_seconds']=r.get('charged_seconds')
            q=r.get('heldout_quality') or {};rejected='EXCEEDS_MARGIN' in small_text(r.get('diagnostic')).upper()
            status='rejected' if rejected else 'provisional';scope='fixed learner update (rollouts excluded)' if panel.endswith('grpo') else 'training loop'
            paths=[Path(x['path']) for x in r.get('evidence',[]) if isinstance(x,dict) and x.get('path','').endswith('.json')][:3]
            evidence=[meta.evidence(OUTPUT/filename),*[meta.evidence(p) for p in paths]]
            point(panel,label,'Historical '+str(c),r.get('started_utc'),metrics,evidence,status,dict(numerical=False,pilot=False,broader=False),note='Retained historical aggregation; exact native comparisons are diagnostics. '+small_text(r.get('diagnostic') or r.get('uncertainty')),scope=scope,run_labels=[label] if label in jobs else [])
    readouts={x['path']:x for x in catalog.get('readouts',[])}
    # Only compact paired readouts are auto-discovered. Large authoritative sources
    # are explicit catalog entries; trace/HTTP journals are never bulk-scanned.
    for p in RESEARCH.glob('*.json'):
        if 'readout' in p.name and 'result' in p.name and 'sft' in p.name and p.stat().st_size<2*2**20 and not any(x in p.name for x in ('profile','bmm','trace','attention','CPU','cpu','critical')):
            key=str(p.relative_to(ROOT));readouts.setdefault(key,dict(path=key,recipe=recipe(p.name),cohort=p.stem))
    known={}
    for kind,path in known_result_paths():
        if path.stat().st_size>2*2**20:
            meta.warnings.append('Known decision exceeds compact metadata cap: '+str(path));continue
        d=meta.load(path)
        if isinstance(d,dict):known.setdefault(kind,[]).append((path,d))
        elif d is not None:meta.warnings.append('Unrecognized non-object decision: '+str(path))
    for path,d in known.get('placement',[]):
        observation=placement_observation(d,meta,jobs)
        if observation:
            row=point('large_sft',observation['label'],observation['cohort'],observation['at'],observation['metrics'],[meta.evidence(path),*observation['evidence']],
                note=('CPU-recovered postcheck with immutable failed outer receipt and completed child; observed resource peaks, sensor coverage and fit are unknown. ' if observation['CPU_recovered_postcheck'] else '')+'Fixed rank placement changes the reduction cohort. Short original-six screen only; matching-control gain, numerical and training quality remain held. DRAM/PCIe/P2P bandwidth and time to equivalent quality are unknown.',scope=observation['scope'],run_labels=[observation['label']])
            row.update(time_kind='Actual completed measurement UTC',source_readout=str(path.relative_to(ROOT)),updates=6,input_tokens=58910,target_tokens=2365,performance_eligible=False,throughput_comparable=False,board_energy_common_interval=True)
            if observation['CPU_recovered_postcheck']:row.update(CPU_recovered_postcheck=True,peak_resource_observations=None,sensor_coverage=None,fit_qualified=False,recovered_timing_qualified=False)
    # Future decisions from the same declared full-VJP writers are joined by
    # operation path and exact metadata SHA. Unknown statuses remain unassessed.
    for path,d in known.get('VJP',[]):
        if d.get('numerical_status')!='FIRST_CURRENT_FULL_F64_VJP_STRICT_FAILURE_RETAINED' or d.get('candidate_full_F64_gates_pass') is not False:
            meta.warnings.append('Unrecognized full-VJP decision; no qualification inferred: '+str(path));continue
        key=str(path.relative_to(ROOT));cfg=readouts.setdefault(key,dict(path=key,recipe='small_sft',cohort='Current full-attention original FP64 gate',label='Current full-attention VJP · declared numerical gate failed',numerical_gate_field='candidate_full_F64_gates_pass',run_label=path.parents[1].name))
        for audit_path,audit in known.get('VJP_CPU',[]):
            if audit.get('operation_result')==dict(path=str(path),sha256=meta.evidence(path)['sha256']) and audit.get('status')=='CURRENT_JOINED_FULL_F64_VJP_STRICT_FAILURE_RETAINED':
                cfg=dict(cfg,independent_readout=str(audit_path.relative_to(ROOT)),independent_job=audit_path.parents[1].name);readouts[key]=cfg
    for key,cfg in readouts.items():
        path=ROOT/key
        if path in (RESEARCH/'sft31-current-hardware-aware-placement-current-resume-20261011-closed-observation-v1.json',RESEARCH/'sft31-current-placement-postcheck-recovery-resume-20261011-closed-observation-v1.json',RESEARCH/'sft31-current-placement-postcheck-recovery-resume-20261011-closed-observation-v2.json'):continue
        if not path.exists():continue
        d=meta.load(path,large=key in {x['path'] for x in catalog.get('readouts',[])});panel=cfg.get('recipe')
        if not d or not panel:continue
        if cfg.get('required_sha256') and meta.evidence(path)['sha256']!=cfg['required_sha256']:
            meta.warnings.append('Declared readout SHA mismatch; no point inferred: '+key);continue
        evidence=[meta.evidence(path)];selection=meta.load(ROOT/cfg['selection']) if cfg.get('selection') else None
        if selection:evidence.append(meta.evidence(ROOT/cfg['selection']))
        qualification_receipt=meta.load(ROOT/cfg['qualification_receipt']) if cfg.get('qualification_receipt') else None
        if qualification_receipt:evidence.append(meta.evidence(ROOT/cfg['qualification_receipt']))
        if cfg.get('qualification_receipt_sha256') and (not qualification_receipt or meta.evidence(ROOT/cfg['qualification_receipt'])['sha256']!=cfg['qualification_receipt_sha256']):
            meta.warnings.append('Declared qualification receipt SHA mismatch; no point inferred: '+key);continue
        qual_time=output_times.get(str(path.resolve())) or instant((selection or {}).get('UTC')) or instant((qualification_receipt or {}).get('finished_utc')) or instant((qualification_receipt or {}).get('closed_utc')) or instant(d.get('created_utc'))
        refs=[]
        for value in walk_paths(d):
            parts=Path(value).parts
            try:label=parts[parts.index('jobs')+1]
            except (ValueError,IndexError):continue
            if label in jobs and label not in refs:refs.append(label)
        last_finish=max((jobs[x]['finish_utc'] for x in refs if jobs[x]['finish_utc']),default=None)
        if qual_time and last_finish and qual_time<last_finish:
            meta.warnings.append('Stale/unbound readout timestamp ignored: '+key);qual_time=output_times.get(str(path.resolve()))
        if not qual_time and cfg.get('pilot_quality_field'):meta.warnings.append('Earned pilot qualification clock is unrecorded; no dated best step: '+key)
        pilot=bool(nested(d,cfg['pilot_quality_field'])) if cfg.get('pilot_quality_field') else bool(cfg.get('pilot_quality',False))
        quality_status=small_text(d.get('status',''));rejected=any(x in quality_status.upper() for x in ('EXCEEDS_MARGIN','QUALITY_FAILED','POINT_ESTIMATE_FAIL'))
        cohort=cfg.get('cohort',path.stem);performance=d.get('performance',d.get('actual_training_loop',{}));performance_path='performance' if 'performance' in d else 'actual_training_loop'
        if cfg.get('performance_path'):
            performance={a:nested(d,cfg['performance_path'].replace('{arm}',a)) for a in d.get('arms',{})};performance_path=cfg['performance_path']
        arm_rows=[(arm,v) for arm,v in performance.items() if isinstance(v,dict) and finite(v.get('input_tokens_per_second')) and finite(v.get('mean_update_seconds'))]
        for arm,v in arm_rows:
            atomic=None
            if cfg.get('raw_provisional_pair'):
                atomic=raw_provisional_pair_arm(d,arm,meta,jobs)
                if atomic is None:continue
                if arm=='candidate' and cfg.get('raw_pilot_rejection'):
                    decision=raw_pilot_rejection(meta,cfg['raw_pilot_rejection'])
                    if decision:atomic['independent_decision']=decision;atomic['evidence'].extend(decision['evidence'])
            elif cfg.get('atomic_loader_pair'):
                atomic=loader_pair_arm(d,arm,meta,jobs,qual_time if d.get('schema') in ('sft31_current_cached6_immutable_layout_performance_readout_v2','sft31_current_grouped_forward_training_binding_performance_readout_v2') else output_times.get(str(path.resolve())))
                if atomic is None:continue
            matched=[]
            explicit=nested(d,'arms.'+arm+'.job') or nested(d,arm+'.job')
            if explicit and Path(explicit).name in jobs:matched=[Path(explicit).name]
            pattern=cfg.get('arm_labels',{}).get(arm)
            if not matched:
                for label in (jobs if pattern else refs):
                    if re.search(pattern or ('(?:^|_)'+re.escape(arm.lower())+'(?:_|$)'),label.lower()):matched.append(label)
            if len(matched)!=1:matched=[]
            at=atomic['at'] if atomic else jobs[matched[0]]['start_utc'] if len(matched)==1 else qual_time or last_finish
            metrics={k:v.get(k) for k in ('input_tokens_per_second','mean_update_seconds','target_tokens_per_second','input_tokens_per_joule')};metrics['gpu_joules']=v.get('joules');metrics['useful_mfu_pct']=v.get('estimated_mfu_pct_of_nominal_dense_bf16');metrics['job_seconds']=d.get('actual_whole_queue_wall',{}).get(arm) or (jobs[matched[0]].get('wall_seconds') if matched else None)
            qualifiers=dict(numerical=False,pilot=pilot,broader=False)
            status='rejected' if rejected else 'pilot-qualified' if pilot and (atomic is None or atomic['performance_eligible']) else 'provisional'
            if atomic:metrics=atomic['metrics']
            row=point(panel,path.stem+' · '+arm,cohort,at,metrics,[*(atomic['evidence'] if atomic else []),*evidence,*sum((jobs[x]['evidence'] for x in matched),[])],status,qualifiers,note=cfg.get('note','')+' '+quality_status+'; '+v.get('scope','')+'; MFU estimates useful FLOPs / nominal dense BF16 peak, not measured instruction utilization. GPU energy is six-board measured-loop energy, excluding CPU/RAM/PSU. Original strict numerical failures and broader quality remain separate.',scope=atomic['scope'] if atomic else 'observed quality endpoint' if cfg.get('primary_metric')=='job_seconds' else 'training loop',run_labels=matched,qualification_utc=(atomic['qualification_utc'] if atomic else qual_time) if pilot else None,primary=cfg.get('primary_metric'),metric_sources=atomic['metric_sources'] if atomic else {k:performance_path.replace('{arm}',arm)+('.'+arm if '{arm}' not in performance_path else '')+'.'+k for k in v if finite(v[k])})
            if row:row.update(source_readout=key,updates=v.get('updates'),arm=arm,throughput_comparable=cfg.get('throughput_comparable',True),input_tokens=v.get('input_tokens'),target_tokens=v.get('target_tokens'),measurement_scope=v.get('scope'),comparison_note=cfg.get('note',''),board_energy_common_interval=cfg.get('board_energy_common_interval'))
            if row and atomic:row.update(atomic_loader_pair=True,time_kind=atomic['time_kind'],measurement_closure_utc=atomic['finish'],performance_eligible=atomic['performance_eligible'],metric_units=atomic['metric_units'],whole_child_board_energy=atomic['whole_child_board_energy'],checkpoint_conditioning=atomic['checkpoint_conditioning'],outer_pair_seconds=atomic['outer_pair_seconds'],outer_pair_receipt=atomic['outer_pair_receipt'],concurrent_host_work=atomic['host_work'],baseline_arm=atomic['baseline_arm'],is_baseline=arm==atomic['baseline_arm'],pilot_quality_reuse=atomic['pilot_quality_reuse'],equivalent_quality_observation=atomic['equivalent_quality_observation'])
            if row and atomic and atomic.get('independent_decision'):
                decision=atomic['independent_decision'];row.update(status='rejected',independent_decision_utc=decision['independent_decision_utc'],independent_decision_status=decision['independent_decision_status'],pilot_decision={k:decision[k] for k in ('point_delta_nats_per_target_token','upper95_nats_per_target_token','margin_nats_per_target_token')});row['note']+=' '+decision['note']
        if cfg.get('fp8_operation_pair'):
            pair=fp8_operation_pair(d,meta,jobs)
            if pair:
                for arm,value in pair['values'].items():
                    row=point(panel,'Actual layer15 down projection · '+('BF16' if arm=='control' else 'FP8 rejected'),cohort,pair['at'],dict(operation_ms=value),[*evidence,*pair['evidence']],status='rejected' if arm=='candidate' else 'provisional',note=cfg.get('note',''),scope='frozen down projection forward + input VJP operation pair',run_labels=[pair['job']['label']],primary='operation_ms',metric_sources={'operation_ms':'measurement.'+('native_wall_ms' if arm=='control' else 'candidate_wall_ms')})
                    if row:row.update(source_readout=key,arm=arm,time_kind='Actual queue receipt; arm clocks unrecorded',measurement_scope=pair['measurement_scope'],measurement_closure_utc=pair['at'],qualification_utc=pair['decision_utc'] if arm=='candidate' else None,performance_eligible=False,metric_units={'operation_ms':'operation pair ms; allocations and dynamic quantization included'},independent_decision_status=d['status'])
        if cfg.get('component') and d.get('timings'):
            qualified=d.get('all8_candidate_arithmetic_qualified') is True
            component_job=jobs.get(d.get('actual_GPU_receipt',{}).get('label'),{})
            for arm,v in d['timings'].items():
                row=point(panel,path.stem+' · '+arm,cohort,component_job.get('start_utc') or qual_time or last_finish,dict(operation_ms=v.get('median_ms')),[*evidence,*component_job.get('evidence',[])],'numerically-qualified' if qualified else 'provisional',dict(numerical=qualified,pilot=False,broader=False),cfg.get('note',''),scope='raw-QK component',run_labels=[component_job['label']] if component_job else [],qualification_utc=qual_time if qualified else None,primary='operation_ms')
                if row:row.update(source_readout=key,arm=arm)
        if cfg.get('component') and d.get('comparison',{}).get('control_HTTP_seconds'):
            for arm,field in (('control','control_HTTP_seconds'),('journal','journal_HTTP_seconds')):
                point(panel,path.stem+' · '+arm,cohort,qual_time or last_finish,dict(operation_seconds=d['comparison'][field]),evidence,note=cfg.get('note',''),scope='fixed ACTING HTTP component',primary='operation_seconds')
        if cfg.get('numerical_gate_field') and nested(d,cfg['numerical_gate_field']) is False:
            gate_job=jobs.get(cfg.get('run_label'),{})
            audit=meta.load(ROOT/cfg['independent_readout']) if cfg.get('independent_readout') else None
            audit_job=jobs.get(cfg.get('independent_job'),{})
            confirmed=bool(audit and audit_job.get('status')=='completed' and audit.get('status')=='CURRENT_JOINED_FULL_F64_VJP_STRICT_FAILURE_RETAINED' and audit.get('operation_result')==dict(path=str(path),sha256=meta.evidence(path)['sha256']) and audit.get('GPU_receipt',{}).get('label')==gate_job.get('label') and audit.get('numerical_qualification') is False and audit.get('identity_join_pass') is True)
            audit_links=[meta.evidence(ROOT/cfg['independent_readout']),*audit_job.get('evidence',[])] if audit else []
            gate_time=(audit_job.get('finish_utc') if confirmed else None) or gate_job.get('finish_utc') or qual_time
            note=cfg.get('note','')+' '+str(d.get('numerical_status',''))+'; '+('independentCPU source/archive and original gate audit confirms rejection.' if confirmed else 'actualGPU report, independentCPU archive/gate audit pending.')+' No timing or quality promotion.'
            row=point(panel,cfg.get('label',path.stem),cohort,gate_time,{},[*evidence,*gate_job.get('evidence',[]),*audit_links],status='rejected',note=note,scope='current full-attention original FP64 numerical gate')
            if row:row.update(source_readout=key,time_kind='Actual independent CPU declared-gate decision' if confirmed else 'Actual GPU receipt; declared numerical rejection',qualification_utc=gate_time if confirmed else None,measurement_closure_utc=gate_job.get('finish_utc'),run_labels=[gate_job['label']] if gate_job else [],independent_readout=cfg.get('independent_readout'),gate_status=dict(identity_join_pass=d.get('identity_join_pass'),candidate_full_F64_gates_pass=d.get('candidate_full_F64_gates_pass'),first_candidate_strict_failure_head=d.get('first_candidate_strict_failure_head'),current_full_attention_VJP_qualified=d.get('current_full_attention_VJP_qualified'),precision_flags_restored=d.get('precision_flags_restored'),native_extension_restored=d.get('native_extension_restored'),archived_owned_source_count=len(d.get('actual_owned_sources',{})),numerical_policy=d.get('numerical_policy'),independent_CPU_confirmed=confirmed,independent_status=(audit or {}).get('status')))
    for path,d in known.get('gQ',[]):
        job=jobs.get(path.parents[1].name,{})
        if d.get('schema')!='sft31_current_case1_same_input_FP64_gQ_v2' or d.get('status')!='FIRST_CANDIDATE_HEAD_REFERENCE_FAILURE_RETAINED' or d.get('original_full_gradient_gate') is not False or d.get('same_represented_inputs_and_incoming') is not True:
            meta.warnings.append('Unrecognized gQ decision; no qualification inferred: '+str(path));continue
        if not job.get('finish_utc'):continue
        audit_path=None;audit=None
        for p,a in known.get('gQ_CPU',[]):
            if a.get('schema')=='sft31_current_case1_FP64_independent_CPU_readout_v2' and a.get('status')=='ACTUAL_REFERENCE_AND_BF16_ROUTE_AUDIT_PASS_STRICT_HEAD23_FAILURE_RETAINED' and a.get('actual_operation_job')==str(path.parents[1]) and a.get('evidence_SHA256',{}).get(str(path))==meta.evidence(path)['sha256'] and a.get('evidence_SHA256',{}).get(str(path.parents[1]/'receipt.json'))==meta.evidence(path.parents[1]/'receipt.json')['sha256'] and a.get('operation_finished_utc')==job['finish_utc'] and a.get('actual_operation_receipt_exit_code')==job.get('exit_code') and a.get('both_gQ_strict_accuracy_qualified') is False and a.get('original_full_gradient_gate') is False and instant(a.get('finished_utc')) and instant(a['finished_utc'])>=job['finish_utc']:
                if audit is None or instant(a['finished_utc'])>instant(audit['finished_utc']):audit_path,audit=p,a
            elif a.get('actual_operation_job')==str(path.parents[1]):
                meta.warnings.append('Unrecognized/unbound independent gQ decision: '+str(p))
        heads=[]
        for h in (audit or d).get('head_reports',[]):
            metrics=h.get('independent_metrics',h.get('metrics',{}))
            heads.append(dict(head=h.get('head',h.get('query_head')),arms={arm:{k:v.get(k) for k in ('coordinate_budget_pass','row_budget_pass','coordinate_violations','row_violations')} for arm,v in metrics.items() if isinstance(v,dict)}))
        at=instant(audit['finished_utc']) if audit else job['finish_utc']
        head_note='; '.join('head'+str(h['head'])+' '+', '.join(arm+': '+str(v['coordinate_violations'])+' coordinate/'+str(v['row_violations'])+' row violations' for arm,v in h['arms'].items()) for h in heads)
        row=point('large_sft','Current case1 gQ · original FP64 gate failed','Current case1 represented-input gQ numerical qualification',at,{},[meta.evidence(audit_path) if audit else None,meta.evidence(path),*job['evidence']],status='rejected',note='Native and candidate are assessed against the same represented-input FP64 reference. '+head_note+'. Native failure is retained as a diagnostic. No training-quality, whole-gradient or performance promotion. '+str((audit or d).get('scope','')),scope='current gQ original FP64 numerical gate')
        if row:row.update(source_readout=str(path.relative_to(ROOT)),independent_readout=str(audit_path.relative_to(ROOT)) if audit else None,time_kind='Actual independent CPU declared-gate decision' if audit else 'Actual GPU receipt; declared numerical rejection',measurement_closure_utc=job['finish_utc'],qualification_utc=at if audit else None,run_labels=[job['label']],gate_status=dict(original_full_gradient_gate=False,both_gQ_strict_accuracy_qualified=False,independent_CPU_confirmed=bool(audit),independent_status=(audit or {}).get('status'),head_reports=heads,numerical_policy=d.get('policy')))
    for path,d in known.get('startup',[]):
        job=jobs.get(path.parents[1].name,{});comparisons=d.get('comparisons',[])
        valid=d.get('status')=='FULL_ROW_ONLY_LOADER_STATE_EXACT_PAIR_CAPTURED' and isinstance(comparisons,list) and len(comparisons)==6 and all(isinstance(x,dict) for x in comparisons) and {x.get('rank') for x in comparisons}==set(range(6)) and all(x.get('all_state_and_aliases_exact') is True and finite(x.get('control_init_seconds')) and finite(x.get('candidate_init_seconds')) for x in comparisons) and d.get('owner_unchanged') is True and d.get('forward_calls')==0 and d.get('order')==['control','candidate'] and d.get('page_cache_or_repeatability_controlled') is False
        if not valid:
            meta.warnings.append('Unrecognized startup decision; no metric inferred: '+str(path));continue
        if job.get('status')!='completed':continue
        for arm in ('control','candidate'):
            seconds=max(x[arm+'_init_seconds'] for x in comparisons)
            if seconds!=d.get('max_'+arm+'_init_seconds'):
                meta.warnings.append('Startup maximum disagrees with rank reports: '+str(path));continue
            row=point('large_sft','Full row-only startup · '+arm,'Full row-only startup component · single ordered pair',job['finish_utc'],dict(startup_seconds=seconds),[meta.evidence(path),*job['evidence']],note='All six parameter/buffer/alias/seed states are exact; zero forward calls. One control-then-candidate startup pair; page cache and repeatability uncontrolled. Arm clocks unrecorded: both points use the actual closed receipt. No whole-job, training-numerical, quality or best-recipe promotion.',scope='full model startup component',run_labels=[job['label']],primary='startup_seconds')
            if row:row.update(source_readout=str(path.relative_to(ROOT)),arm=arm,time_kind='Actual queue receipt; arm clocks unrecorded',state_exact=True,forward_calls=0,order=d['order'],page_cache_or_repeatability_controlled=False)
    # Retain declared-gate failures even when their independent reader closed C0.
    strict_path=RESEARCH/'e2b-compact-empirical-numerical-resume-20261008-result-v1.json'
    strict=meta.load(strict_path)
    if strict and strict.get('original_strict_dQ_qualified') is False:
        row=point('small_sft','Compact dQ · original strict numerical gate failed','Original compact dQ strict represented-input qualification',strict.get('created_utc'),{},[meta.evidence(strict_path)],status='rejected',note='Independent reader C0 retained original strict dQ failures. Later limited empirical and curated-population pilot support do not erase this gate; no tolerance relaxation is implied.',scope='original strict numerical gate')
        if row:row['source_readout']=str(strict_path.relative_to(ROOT))
    # Original genuine K6 readouts: their zero-variance skip is never a learner update.
    for path in RESEARCH.glob('e2b-next-TRAIN*-readout-resume-*-result-*.json'):
        d=meta.load(path)
        if not d or not d.get('all6_qualified'):continue
        receipt=d.get('GPU_receipt',{});label=receipt.get('label');job=jobs.get(label,{});at=job.get('start_utc') or instant(receipt.get('finished_utc'))
        if not at:continue
        multi_epoch=d.get('explicit_original_multi_epoch_resume') is True
        note='Six genuinely graded trajectories. Original zero-variance skip; no learner update.' if d.get('original_zero_variance_skip_required') else 'Original genuine group; learner/quality qualification remains separate.'
        if multi_epoch:note+=' Two actual epochs: plotted wall is suffix2–5 job only, while0/1 remain earned from the earlier failed job. Complete group wall is unmeasured.'
        row=point('small_grpo',f"Original #{d['task_number']} {d['task_id']}",f"Original K6 task #{d['task_number']} (same-policy, task-specific)",at,dict(job_seconds=receipt.get('wall_seconds')),[meta.evidence(path),*job.get('evidence',[])],status='skipped' if d.get('original_zero_variance_skip_required') else 'provisional',note=note,scope='suffix2–5 queue job + retained0/1; original skip' if multi_epoch else 'K6 collection and original skip',run_labels=[label] if label else [])
        if row:row.update(source_readout=str(path.relative_to(ROOT)),qualification_utc=output_times.get(str(path.resolve())),multi_epoch=multi_epoch)
    # Deduplicate legacy points by exact run/cohort/scope; never merge cohorts.
    unique={}
    for e in events:unique[(e['id'],e.get('cohort_id'))]=e
    events=sorted(unique.values(),key=lambda x:(x['at_utc'],x['id']))
    panels=[]
    for pid,title in RECIPES.items():
        rows=[e for e in events if e['recipe']==pid];cohorts={}
        for e in rows:
            if e.get('cohort_id'):cohorts.setdefault(e['cohort_id'],dict(id=e['cohort_id'],label=e['cohort_label'],scope=e['scope'],primary_metric=e['primary_metric']))
        selected=max((e for e in rows if e.get('cohort_id') and e.get('performance_eligible',True) and e.get('throughput_comparable',True) and e['scope'] in ('training loop','observed quality endpoint','original6 warm-cache whole child') and e['qualification']['pilot']),key=lambda x:x.get('qualification_utc') or x['at_utc'],default=None)
        if selected is None:selected=max((e for e in rows if e.get('cohort_id') and e['metrics']),key=lambda x:x['at_utc'],default=None)
        st=state.get('stages',{}).get(STATE_KEYS[pid],{});running=[a for a in activities if a['recipe']==pid and a['status']=='running'];current=work_text(st.get('current_experiment')) or ('Running '+running[-1]['label'] if running else small_text(st.get('state','No current measured recipe qualification.')))
        next_indices={'small_sft':0,'small_grpo':1,'large_sft':2,'large_grpo':3};next_work=state.get('next_work',[]);next_text=work_text(st.get('next_prepared_experiment')) or (next_work[next_indices[pid]] if len(next_work)>next_indices[pid] else 'See retained optimization state.')
        if pid=='small_grpo' and any(e['status']=='skipped' for e in rows):
            if 'no fresh repaired cycle has launched' in current:meta.warnings.append('Small-GRPO state summary is stale relative to earned original K6 readouts; dashboard uses the earned groups.');current='Original K6 groups earned; zero variance caused original skip, so genuine learner update remains pending.'
        blocking=work_text(st.get('blocking_dependency')) or ('Broader training quality and complete hardware lower bounds remain unproven. '+small_text(st.get('qualification','Complete rollout-to-update learner/quality evidence pending.')))
        current_evidence=[]
        for reference in st.get('current_work_evidence',[]):
            link=meta.evidence(reference['path'])
            if link and link['sha256']==reference['sha256'] and link['bytes']==reference['bytes']:
                current_evidence.append(dict(link,label=reference.get('label',Path(reference['path']).name)))
            else:meta.warnings.append('Current-work evidence identity mismatch: '+reference['path'])
        panels.append(dict(id=pid,title=title,events=rows,cohorts=list(cohorts.values()),default_cohort=selected.get('cohort_id') if selected else None,current=current,next=next_text,blocking=blocking,complete_cycle_qualified=False if pid.endswith('grpo') else None,evidence=[meta.evidence(STATE),*current_evidence]))
    overview=make_overview(meta,ROOT,panels,jobs,now,instant)
    data=dict(schema='four_recipe_improvement_timeline_v1',generated_utc=now,generated_IST=datetime.fromisoformat(now).astimezone(IST).isoformat(),timezone='Asia/Kolkata',panels=panels,activities=activities,simple_overview=overview,
        goal_status=state.get('goal_status','unknown'),hardware_limit_reached=False,policy=catalog.get('policy',''),state_updated_utc=state.get('updated_utc',state.get('utc')),warnings=meta.warnings,
        evidence=list(meta.links.values()),scheduling=dict(queue_snapshot=queue_status,dispatch=dispatch,evidence=[x for x in (meta.evidence(QUEUE_STATUS),meta.evidence(DISPATCH)) if x],limitation='Retained snapshot only; blank intervals do not establish GPU availability or utilization.'),refresh=dict(mode='Quiet metadata watcher; receipts/readouts/state changes only',poll_seconds=60,notifications=False,queue_sources_modified=False),metadata_bytes_read=meta.bytes_read)
    # Exact dates are encoded independently of browser display locale.
    for p in panels:
        for e in p['events']:e['at_IST']=datetime.fromisoformat(e['at_utc']).astimezone(IST).isoformat()
    data['revision']=hashlib.sha256(json.dumps({k:v for k,v in data.items() if k not in ('generated_utc','generated_IST')},sort_keys=True).encode()).hexdigest()
    return data


def signature():
    paths=[STATE,DISPATCH,CATALOG,Path(__file__),TEMPLATE,SIMPLE_TEMPLATE,Path(__file__).with_name('simple_hardware_overview.py'),ROOT/PROGRESS,OUTPUT/'metrics.json',OUTPUT/'short-screens.json']
    paths.extend(ROOT/path for _,path in counter_sources(ROOT))
    paths.extend(QUEUE.glob('*/job.json'));paths.extend(QUEUE.glob('*/receipt.json'));paths.extend(QUEUE.glob('*/launch.json'))
    paths.extend(p for p in RESEARCH.glob('*.json') if any(x in p.name for x in ('readout','root-selection','result')))
    paths.extend(path for _,path in known_result_paths())
    return tuple(sorted((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths if p.exists()))


def controlled_job_running():
    """Defer refresh during full-six reservations or a fully allocated CPU budget."""
    try:
        status=json.loads(QUEUE_STATUS.read_text())
        cpu_threads=0
        for entry in [*status.get('running',[]),*status.get('pending',[])]:
            label=entry.get('label') if isinstance(entry,dict) else entry
            if not isinstance(label,str):continue
            manifest=json.loads((QUEUE/label/'job.json').read_text())
            if set(manifest.get('gpus',[]))==set(range(6)):return True
            if entry in status.get('running',[]):cpu_threads+=manifest.get('cpu_threads',0)
        if cpu_threads>=status.get('budgets',{}).get('cpu_threads',26):return True
    except (OSError,ValueError,TypeError):return True
    return False


def build():
    start=time.monotonic();data=collect();OUTPUT.mkdir(exist_ok=True)
    encoded=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</',r'<\/')
    document=SIMPLE_TEMPLATE.read_text().replace('__DATA__',encoded)
    detailed=TEMPLATE.read_text().replace('__DATA__',encoded)
    for name,body in (('improvement_timeline.json',json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n'),('improvement_timeline.html',document),('improvement_timeline_details.html',detailed)):
        target=OUTPUT/name;temporary=target.with_suffix(target.suffix+'.tmp');temporary.write_text(body);temporary.replace(target)
    return dict(HTML=str(OUTPUT/'improvement_timeline.html'),details=str(OUTPUT/'improvement_timeline_details.html'),data=str(OUTPUT/'improvement_timeline.json'),events=sum(len(p['events']) for p in data['panels']),activities=len(data['activities']),warnings=len(data['warnings']),seconds=time.monotonic()-start,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,metadata_bytes_read=data['metadata_bytes_read'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--watch',action='store_true');p.add_argument('--interval',type=int,default=60);a=p.parse_args()
    if not 30<=a.interval<=3600:raise ValueError('Watcher interval must be30–3600s')
    previous=None
    while True:
        if a.watch:
            try:status=json.loads(STATE.read_text()).get('goal_status')
            except (OSError,ValueError):status=None
            if status in ('paused','complete'):return
        current=signature()
        if current!=previous and not (a.watch and controlled_job_running()):
            signal.alarm(120);r=build();signal.alarm(0);previous=current
            if not a.watch:print(json.dumps(r));return
        if not a.watch:return
        # The watcher remains local and silent, and stops with the goal.
        try:status=json.loads(STATE.read_text()).get('goal_status')
        except (OSError,ValueError):status=None
        if status in ('paused','complete'):return
        time.sleep(a.interval)


if __name__=='__main__':main()
