"""CPU-only selected-card sensor ledger. Default dry; ROOT must supply FINAL hashes."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

LAB = Path(__file__).resolve().parents[1]
ARTIFACT = LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTEIGHTASYNC1'
ACTIVITY = ARTIFACT / 'ROOT_passive_selected_activity_v1.jsonl'
CLOSURE = ARTIFACT / 'root_actual_complete_update_export_v1.json'
OUTPUT = LAB / 'reports/ROOT_CURRENT_eight_selected_GPU_activity_cost_CPU_v1.json'
MARKDOWN = OUTPUT.with_suffix('.md')
TYPE = {0:'RTX5090',1:'RTX5090',2:'RTX4090',3:'RTX4090',4:'RTX4090',5:'RTX5090'}
QUERY = 'index,uuid,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,utilization.gpu,memory.used'
FIELDS = ('sm_clock_MHz','memory_clock_MHz','power_W','temperature_C','GPU_activity_percent','memory_used_MiB')
CONSERVATIVE_START = '2026-10-05T21:03:07.988144+00:00'


def require(value, message):
    if not value: raise ValueError(message)


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def link(path): return {'path':str(path),'sha256':sha(path)}


def seconds(value):
    parsed = datetime.fromisoformat(value)
    require(parsed.utcoffset() is not None, 'Timezone-aware UTC required')
    return parsed.timestamp()


def sensor(value):
    try: number = float(value.strip())
    except ValueError: return None
    return number if math.isfinite(number) and number >= 0 else None


def parse_samples(lines, manifest, owner):
    result = []; previous = None
    for number, line in enumerate(lines, 1):
        if not line.strip(): continue
        row = json.loads(line)
        require(row['owner_invocation_id'] == owner['invocation_id'] and row['query'] == QUERY,
            'Every saved sample must bind exact new owner/query')
        before, after = row['before'], row['after']
        for stamp in (before,after):
            require(type(stamp['time_ns']) is type(stamp['monotonic_ns']) is int
                and abs(seconds(stamp['UTC']) - stamp['time_ns']/1e9) <= .001,
                'Only actual paired UTC/time_ns/monotonic timestamps admitted')
        require(after['monotonic_ns'] >= before['monotonic_ns'] and after['time_ns'] >= before['time_ns'],
            'Sensor query timestamp bounds reversed')
        midpoint = (before['monotonic_ns'] + after['monotonic_ns']) / 2e9
        require(previous is None or midpoint > previous, 'Actual sample midpoint order must increase')
        cards = {}
        for parts in csv.reader(row['csv'].splitlines()):
            require(len(parts) == 8, 'Fixed eight-column selected sensor query required')
            index = int(parts[0]); require(index in TYPE and index not in cards, 'Only six distinct selected cards admitted')
            require(parts[1].strip() == manifest['resource_request']['gpu_uuids'][index], 'Actual saved physical UUID differs')
            cards[index] = dict(zip(FIELDS, (sensor(value) for value in parts[2:])))
        require(set(cards) == set(TYPE), 'All six card rows required in every saved complete sample')
        result.append({'midpoint_monotonic_seconds':midpoint,'before':before,'after':after,'cards':cards,
            'query_span_seconds':(after['monotonic_ns']-before['monotonic_ns'])/1e9})
        previous = midpoint
    require(len(result) >= 2, 'At least two finalized complete samples required')
    return result


def summary(points, field):
    values = [point['value'][field] for point in points if point['value'][field] is not None]
    integral = duration = 0.; pairs = 0
    for left,right in zip(points,points[1:]):
        a,b = left['value'][field],right['value'][field]
        if a is None or b is None: continue
        dt = right['time'] - left['time']
        integral += .5*(a+b)*dt; duration += dt; pairs += 1
    return {'valid_sample_count':len(values),'missing_sample_count':len(points)-len(values),
        'minimum':min(values) if values else None,'median':statistics.median(values) if values else None,
        'maximum':max(values) if values else None,'trapezoid_time_weighted_mean':integral/duration if duration else None,
        'covered_pair_seconds':duration,'covered_pairs':pairs,'integral_value_seconds':integral}


def analyze(samples, manifest, owner, closure):
    first,last = samples[0],samples[-1]
    interval = last['midpoint_monotonic_seconds']-first['midpoint_monotonic_seconds']
    gaps = [b['midpoint_monotonic_seconds']-a['midpoint_monotonic_seconds'] for a,b in zip(samples,samples[1:])]
    require(closure['status'] == 'pass' and closure['phase'] == 'update_export_only_before_fresh'
        and closure['original_worker_epoch_gone'] is closure['selected_GPU_apps_absent'] is True
        and closure['campaign_counter_mutations'] == 0, 'Original naturally completed update proof required')
    ended = closure['ended_lease']
    require(ended['id'] == manifest['id'] == ARTIFACT.name and ended['unit'] == owner['unit']
        and ended['main_pid_at_launch'] == str(owner['main_pid']) and ended['ended'] is True
        and ended['state_at_launch'] == 'ended', 'Same exact natural-ended update reservation required')
    lease_seconds = seconds(ended['ended_utc'])-seconds(ended['started_utc'])
    require(lease_seconds > 0, 'Positive exact registered reservation interval required')
    cards = {}
    for index in TYPE:
        points = [{'time':sample['midpoint_monotonic_seconds'],'value':sample['cards'][index]} for sample in samples]
        metrics = {field:summary(points,field) for field in FIELDS}
        power = metrics['power_W']
        cards[str(index)] = {'physical_index':index,'GPU_type':TYPE[index],'UUID':manifest['resource_request']['gpu_uuids'][index],
            'sampled_metrics':metrics,'approximate_sensor_energy_J':power['integral_value_seconds'],
            'approximate_sensor_energy_kWh':power['integral_value_seconds']/3.6e6,
            'exact_registered_reservation_card_hours':lease_seconds/3600}
    by_type = {}
    for kind in ('RTX5090','RTX4090'):
        indices = [i for i in TYPE if TYPE[i] == kind]
        by_type[kind] = {'physical_indices':indices,'card_count':len(indices),
            'exact_registered_reservation_card_hours':len(indices)*lease_seconds/3600,
            'approximate_sampled_sensor_energy_kWh':sum(cards[str(i)]['approximate_sensor_energy_kWh'] for i in indices)}
    phase_durations = {}
    for key, spec in closure['all6_update_rank'].items():
        path = Path(spec['path']); require(path.is_relative_to(ARTIFACT) and path.suffix == '.json', 'Small saved rank metadata only')
        require(sha(path) == spec['sha256'], 'Create-only saved rank metadata changed')
        row = load(path)
        phase_durations[key] = {'backward_seconds':row['backward_seconds'],'rounds':row['rounds'],'real_segments':row['real_segments']}
    return {'kind':'ROOT_CURRENT_eight_selected_GPU_activity_cost_CPU_v1','status':'pass_closed_saved_metadata_scope_only',
        'owner':owner,'sample_count':len(samples),'selected_physical_indices':list(TYPE),'GPU6_read':False,
        'sampling':{'first_query_before':first['before'],'last_query_after':last['after'],
            'power_integration_start_midpoint_monotonic_seconds':first['midpoint_monotonic_seconds'],
            'power_integration_end_midpoint_monotonic_seconds':last['midpoint_monotonic_seconds'],
            'observed_midpoint_interval_seconds':interval,'query_span_seconds':{'minimum':min(s['query_span_seconds'] for s in samples),
                'median':statistics.median(s['query_span_seconds'] for s in samples),'maximum':max(s['query_span_seconds'] for s in samples)},
            'sample_gap_seconds':{'minimum':min(gaps),'median':statistics.median(gaps),'maximum':max(gaps)},
            'gaps_above_5x_median':sum(gap>5*statistics.median(gaps) for gap in gaps),
            'first_query_seconds_after_registered_lease_start':seconds(first['before']['UTC'])-seconds(ended['started_utc']),
            'first_query_seconds_after_conservative_cycle_start':seconds(first['before']['UTC'])-seconds(CONSERVATIVE_START),
            'preobserver_startup_energy_estimated':False,'postobserver_tail_energy_estimated':False,
            'sampling_coverage_is_update_only':True},
        'cards':cards,'GPU_type_totals':by_type,
        'aggregate_approximate_sampled_sensor_energy_kWh':sum(row['approximate_sensor_energy_kWh'] for row in cards.values()),
        'reservation':{'started_utc':ended['started_utc'],'ended_utc':ended['ended_utc'],'lease_wall_seconds':lease_seconds,
            'exact_registered_all6_card_hours':6*lease_seconds/3600,'scope':'THIS original update lease only, not fresh/wholecampaign/activekernel/energy'},
        'recorded_rank_phase_durations':phase_durations,'GPU_sample_to_backward_phase_assignment':None,
        'phase_start_timestamps_available':False,'reason':'Actual rank backward durations exist; no timestamp boundary witnesses in selected admission/build receipts. No BW start inferred.',
        'conservative_cycle_start_UTC':CONSERVATIVE_START,'conservative_start_scope':'preceding closed calibration handoff, not exact candidate invocation',
        'sensor_energy_semantics':'Approximate trapezoid of sampled device power.draw at query midpoints. Not a meter/device energy counter, not whole-host energy. Linear interpolation and sparse/missing/gapped data have unquantified error. No startup/tail extrapolation.',
        'GPU_activity_semantics':'NVML GPU busy activity percentage, not SM occupancy, tensor-core peak efficiency, FLOP utilization or a power/thermal bottleneck proof.',
        'memory_semantics':'Sensor-sampled device memory.used highwater only, not Torch allocated/reserved peak or fullmodel capacity proof.',
        'performance_or_physics_ceiling_claimed':False,'production_admission':False,'goal_complete':False,
        'GPU_actions':0,'service_actions':0,'lease_actions':0,'payload_reads':0}


def self_check():
    points = [{'time':0.,'value':{'power_W':100.}},{'time':10.,'value':{'power_W':200.}}]
    row = summary(points,'power_W')
    require(row['integral_value_seconds']==1500 and row['trapezoid_time_weighted_mean']==150, 'Trapezoid energy/time-weighted units incorrect')
    points[1]['value']['power_W']=None
    require(summary(points,'power_W')['covered_pair_seconds']==0, 'Missing samples must not gain interpolated energy')
    require(sensor('N/A') is None and sensor('nan') is None and sensor('0')==0, 'Sensor missing/zero handling incorrect')
    return {'CPU_self_checks':'pass','count':3,'GPU_actions':0,'live_reads':0,'growing_activity_file_read':False}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true');parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--activity-final-sha');parser.add_argument('--update-closure-sha')
    args=parser.parse_args(argv)
    if args.self_check: return self_check()
    if not args.execute:
        return {'status':'CPU_staging_only_wait_ROOT_final_SHA_and_natural_update_closure','runtime_actions':0,
            'growing_file_hashed':False,'final_reports_created':False,'required_future_flags':['--execute','--activity-final-sha','--update-closure-sha']}
    require(args.activity_final_sha and args.update_closure_sha, 'ROOT final activity SHA AND natural update closure SHA required')
    require(sha(ACTIVITY)==args.activity_final_sha and sha(CLOSURE)==args.update_closure_sha,
        'Only ROOT-finalized exact saved observer/closure files may be summarized')
    manifest=load(ARTIFACT/'manifest.json');owner=load(ARTIFACT/'parent_owned_v1.json');closure=load(CLOSURE)
    samples=parse_samples(ACTIVITY.read_text().splitlines(),manifest,owner)
    report=analyze(samples,manifest,owner,closure)
    report.update(activity_finalized_by_ROOT_SHA_required=True,observer_process_not_queried=True,
        inputs={'activity':link(ACTIVITY),'update_closure':link(CLOSURE),'manifest':link(ARTIFACT/'manifest.json'),
            'owner':link(ARTIFACT/'parent_owned_v1.json'),'reader_source':link(Path(__file__))})
    lines=['# CURRENT eight-stream selected GPU activity and cost','',
        'Saved sensor samples only. All-six update reservation is separate from sensor-estimated energy.','',
        '| GPU type | Cards | Registered card-hours | Approximate sampled device energy (kWh) |','|---|---:|---:|---:|']
    for kind,row in report['GPU_type_totals'].items():
        lines.append(f"| {kind} | {row['card_count']} | {row['exact_registered_reservation_card_hours']:.8f} | {row['approximate_sampled_sensor_energy_kWh']:.6f} |")
    lines += ['',f"Samples: {len(samples)}; midpoint integration span: {report['sampling']['observed_midpoint_interval_seconds']:.3f}s.",
        f"Sampling starts {report['sampling']['first_query_seconds_after_registered_lease_start']:.3f}s after the registered update lease, and {report['sampling']['first_query_seconds_after_conservative_cycle_start']:.3f}s after the conservative preceding handoff start. Startup/tail energy is not extrapolated.",'',
        report['sensor_energy_semantics'],'',report['GPU_activity_semantics'],'',report['memory_semantics'],'',
        'No backward phase is assigned to sensor samples: actual per-rank duration exists, but a timestamp boundary does not. No fullcycle physical optimum, optimized32k, production or quality claim.','',
        f"[Exact JSON ledger]({OUTPUT})"]
    require(not OUTPUT.exists() and not MARKDOWN.exists(), 'Create-only final report paths required')
    with OUTPUT.open('x') as handle:json.dump(report,handle,sort_keys=True,indent=2);handle.write('\n')
    with MARKDOWN.open('x') as handle:handle.write('\n'.join(lines)+'\n')
    return {'status':report['status'],'report':link(OUTPUT),'markdown':link(MARKDOWN),'GPU_actions':0,'payload_reads':0}


if __name__=='__main__':print(json.dumps(main(),sort_keys=True))
