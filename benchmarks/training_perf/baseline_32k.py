"""Quiet local six-recipe 32K baseline graphs from retained evidence only."""
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'benchmarks/results/training_perf'
JOBS = RESULTS / 'gpu_queue/jobs'
RESEARCH = ROOT / 'benchmarks/training_perf/research'


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def link(path):
    return '/' + quote(str(path.relative_to(ROOT)))


def common600_memory_pct(counters):
    if len(counters) != 6 or {device.get('gpu') for device in counters} != set(range(6)):
        return None
    whole = [[row for row in device.get('windows', []) if row.get('index') is None]
             for device in counters]
    if any(len(rows) != 1 or rows[0].get('seconds') != 600
           or not rows[0].get('full_window_counter_coverage') for rows in whole):
        return None
    values = [rows[0].get('DRAM_PCIe_read_write_GB_s_lower') for rows in whole]
    if any(not isinstance(value, list) or len(value) != 3
           or not isinstance(value[0], (int, float)) or not math.isfinite(value[0])
           or value[0] < 0 for value in values):
        return None
    return 100*sum(value[0] for value in values)/8400


def sustained_mfu_status(measured, target):
    """MFU consistency only; numerical, quality and other metric gates stay separate."""
    unknown = dict(status='unknown', below_target_minutes=[])
    if not measured or not measured.get('native_runtime_complete') or not measured.get('observer_capture_complete'):
        return unknown
    common = measured.get('common600', {})
    if any(type(common.get(key)) is not int for key in ('start_ns', 'end_ns', 'observed_end_ns')):
        return unknown
    if (not common.get('actual_all6_ingress') or not common.get('ingress_waits_included')
            or common['end_ns']-common['start_ns'] != 600_000_000_000
            or common['observed_end_ns'] < common['end_ns']):
        return unknown
    work = measured.get('useful_FLOPs', {})
    if (work.get('nominal_peak_TFLOPS') != [209.5, 209.5, 165.2, 165.2, 165.2, 209.5]
            or work.get('full_six_peak_TFLOPS') != 1124.1):
        return unknown
    windows = work.get('windows', [])
    if len(windows) != 10 or [row.get('index') for row in windows] != list(range(10)):
        return unknown
    rows = [work.get('whole', {}), *[row.get('full_six', {}) for row in windows]]
    bounds = [(row.get('MFU_lower_pct'), row.get('MFU_upper_pct')) for row in rows]
    if any(not isinstance(lo, (int, float)) or not isinstance(hi, (int, float))
           or not math.isfinite(lo) or not math.isfinite(hi) or not 0 <= lo <= hi for lo, hi in bounds):
        return unknown
    failed = [index+1 for index, (_, hi) in enumerate(bounds[1:]) if hi < target]
    status = 'below_target' if bounds[0][1] < target or failed else (
        'mfu_met' if all(lo >= target for lo, _ in bounds) else 'unknown')
    return dict(status=status, below_target_minutes=failed)


def small_sft_candidate_card(measured, evidence_href):
    """Publish a closed candidate only after its separate milestone and pilot gates."""
    if not measured or measured.get('schema') != 'small_sft_closed600_readout_v1' or not all(
            measured.get(key) is True for key in ('performance_milestone_over10_qualified',
                'operation_numerical_qualified', 'matched_update17_heldout_pilot_pass')):
        return None
    if sustained_mfu_status(measured, 10)['status'] != 'mfu_met':
        return None
    work, energy = measured['useful_FLOPs'], measured['energy']
    whole = work['whole']
    power = next(row for row in energy['windows'] if row['index'] is None)
    start = datetime.fromtimestamp(measured['ingress_witnesses'][0]['utc_ns'] / 1e9, timezone.utc)
    charts = dict(mfu=[], bandwidth=[], power=[])
    for window in work['windows']:
        index, bounds = window['index'], window['full_six']
        at = (start + timedelta(seconds=60 * (index + 1))).isoformat()
        charts['mfu'].append(dict(at=at, value=None, lower=bounds['MFU_lower_pct'],
            upper=bounds['MFU_upper_pct'], series='60-second MFU bounds', href=evidence_href,
            note='Actual useful-work completion bounds; communication and waits included'))
        devices = [next(row for row in device['windows'] if row['index'] == index)
                   for device in measured['counters']]
        for column, series, reference in [(0, 'Memory', 8400),
                (1, 'PCIe read', 6 * 31.5076923077), (2, 'PCIe write', 6 * 31.5076923077)]:
            charts['bandwidth'].append(dict(at=at, value=None,
                lower=100 * sum(row['DRAM_PCIe_read_write_GB_s_lower'][column] for row in devices) / reference,
                upper=100 * sum(row['DRAM_PCIe_read_write_GB_s_upper'][column] for row in devices) / reference,
                series=series + ' · 60-second bounds', href=evidence_href,
                note='Same common minute; straddling counter samples bounded without interpolation'))
        watts = next(row for row in energy['windows'] if row['index'] == index)
        charts['power'].append(dict(at=at, value=None, lower=watts['watts_lower'],
            upper=watts['watts_upper'], series='Six boards · 60-second bounds', href=evidence_href,
            note='Same common minute; bracketed cumulative board-energy counters'))
    return dict(status='Measured · all ten minutes above 10% MFU · held-out pilot passed',
        cohort='E2B BF16 natural32K; native local forward/window backward; sixteen cached attention outputs; GPUs0–5',
        scope='Hybrid attention with sixteen cached outputs. Actual useful-work bounds over a common600 interval include validation, Adam, DDP, inter-update waits and observer overhead.',
        average_mfu_pct=None, average_mfu_range=[whole['MFU_lower_pct'], whole['MFU_upper_pct']],
        average_memory_pct=common600_memory_pct(measured['counters']),
        memory_average_kind='common600 lower bound; straddling counter bytes bounded',
        average_power_watts=None, average_power_range=[power['watts_lower'], power['watts_upper']],
        average_power_scope_seconds=600, productive_seconds=600, updates=measured['updates'],
        summary_scope='600-second common measurement · scope & evidence', input_tokens_per_second=None,
        board_energy_scope=energy['scope'], common600_energy_joules=[power['joules_lower'], power['joules_upper']],
        common600_power_watts=energy['windows'], minute_measurement=work,
        counter_600_measurement=measured['counters'], charts=charts,
        numerical=True, pilot=True, broader=False, numerical_scope=measured['numerical_scope'],
        quality_scope=measured['quality_scope'], heldout_quality=measured['heldout_quality'],
        sustained_mfu={str(target): sustained_mfu_status(measured, target) for target in (10, 15, 20, 25)},
        dependency='The full 600-second interval and all ten minutes exceed 10% useful MFU. Retained attention forward/backward numerical checks and the external NLL pilot at update 17 passed. Broader training quality and convergence remain unqualified.')


def build():
    cards = [dict(id=key, name=name, status='Awaiting a genuine 32K baseline',
                  average_mfu_pct=None, average_memory_pct=None, average_power_watts=None,
                  productive_seconds=None, numerical=False, pilot=False, broader=False,
                  sustained_mfu={str(target): sustained_mfu_status(None, target) for target in (10, 15, 20, 25)},
                  charts=dict(mfu=[], bandwidth=[], power=[]), evidence=[])
             for key,name in [('small_sft','Small SFT'),('large_sft','Large SFT'),
                              ('small_grpo','Small GRPO'),('large_grpo','Large GRPO')]]
    queue = read(RESULTS/'gpu_queue/status.json') or {}
    for card, size, cohort in [(cards[0],'small','Native SDPA; frozen MLP chunk checkpoints'),
                                (cards[1],'large','Native W4/BF16 body; FP32 tiled attention; GPU raw-weight shards')]:
        readouts = [(path,read(path)) for path in RESEARCH.glob(f'baseline32k-{size}-sft-readout-v*.json')]
        readouts = [(path,result) for path,result in readouts if result and result.get('operational_training_complete')]
        evidence_path,result = max(readouts,key=lambda pair:pair[1]['points'][-1]['at_utc']) if readouts else (None,None)
        card['cohort'] = f'32K cap; six natural documents of32,078–32,212 tokens; {cohort}; GPUs0–5'
        card['current_experiment'] = next((label for label in queue.get('running',[]) if f'{size}-sft' in label.lower()),None)
        card['next_prepared_experiment'] = next((label for label in queue.get('pending',[]) if f'{size}-sft' in label.lower()),None)
        if not result:
            card['dependency'] = '600 productive seconds with real loss, backward and Adam; capacity checks alone cannot supply training MFU.'
            continue
        job = JOBS/result['label']
        card.update(status='Measured · numerical and training quality pending',
            average_mfu_pct=result['average_useful_mfu_pct'],productive_seconds=result['productive_seconds'],
            updates=result['updates'],average_power_watts=result['mean_board_watts'],
            input_tokens_per_second=result['input_tokens_per_second'],scope=result['timing_scope'],
            board_energy_scope=result['board_energy_scope'],
            average_PCIe_read_pct=result.get('whole_loop_PCIe_read_lower_bound_reference_pct'),
            average_PCIe_write_pct=result.get('whole_loop_PCIe_write_lower_bound_reference_pct'))
        card['evidence'] = [link(job/'job.json'),link(evidence_path),link(job/'receipt.json')]
        capacity = RESEARCH/'baseline32k-large-SFT600-observer-capacity-readout-v1.json'
        if size == 'large' and capacity.exists():
            card['evidence'].append(link(capacity))
            card['dependency'] = 'The capture completed one real update on all six GPUs. Tighter timestamps are needed to verify each minute of the ten-minute run; no new qualified MFU result yet.'
        if size == 'large':
            capture_label = 'baseline32k-large-attention-fused-op-capture-v1'
            if capture_label in queue.get('running', []):
                card['current_experiment'] = capture_label
                card['dependency'] = 'Capturing real 32K attention inputs for the fused backward kernel. This diagnostic cannot qualify a speedup.'
            capture_prep = RESEARCH/'baseline32k-large-attention-fused-op-capture-PREP-v1.json'
            if capture_prep.exists():
                card['evidence'].append(link(capture_prep))
            captured = RESEARCH/'baseline32k-large-attention-fused-op-capture-readout-v1.json'
            if captured.exists():
                card['evidence'].append(link(captured))
                card['dependency'] = 'Real attention inputs were retained. The bandwidth recorder failed at finalization; kernel numerical checks are separate and no new qualified training MFU is available.'
            numerical = RESEARCH/'baseline32k-large-attention-fused-op-numerical-readout-v2.json'
            screen = read(numerical)
            if screen and screen.get('nonzero_general_gradient_diagnostic_pass'):
                card['evidence'].append(link(numerical))
                card['dependency'] = 'The fused attention operation passed the real-gradient screen and ran about 4× faster. Full attention, training speed and sustained MFU still need validation.'
            for name in ('baseline32k-large-attention-fused-tuning-actual-readout-v1.json',
                         'baseline32k-large-attention-fused-op-integration-readout-v1.json'):
                if (RESEARCH/name).exists():
                    card['evidence'].append(link(RESEARCH/name))
            if (RESEARCH/'baseline32k-large-attention-fused-op-integration-readout-v1.json').exists():
                card['dependency'] = 'The 4× operation candidate remains provisional. Full attention failed shared forward and query-gradient accuracy checks; the smaller launch tiles were slower. Sustained MFU still needs verification.'
            clock = RESEARCH/'baseline32k-event-completion-probe-actual-readout-v1.json'
            if clock.exists():
                card['evidence'].append(link(clock))
            stages = RESEARCH/'baseline32k-large-attention-sparse-stage-analysis-v1.json'
            if stages.exists():
                card['evidence'].append(link(stages))
            if card['current_experiment'] == 'baseline32k-large-SFT600-original-query600-v1':
                card['dependency'] = 'Measuring the unchanged training loop for at least ten minutes after warm-up. Actual minute-by-minute useful work and bandwidth coverage are pending; the fused kernel remains provisional.'
        if card['current_experiment'] in ('baseline32k-small-SFT600-original-query600-v1', 'baseline32k-small-SFT600-original-query600-v2'):
            card['dependency'] = 'Measuring the original small training loop after warm-up. Ten-minute and per-minute bounds are pending; numerical and training quality remain held.'
        for point in result['points']:
            card['charts']['mfu'].append(dict(at=point['at_utc'],value=point['mfu_pct'],series='Useful MFU',
                note=f"Update {point['update']} · {point['seconds']:.2f}s · {point['input_tokens_per_second']:.0f} input tokens/s",href=link(job/'worker/rank0.json')))
        if result.get('whole_loop_DRAM_lower_bound_reference_pct') is not None:
            card['average_memory_pct'] = result['whole_loop_DRAM_lower_bound_reference_pct']
            card['memory_average_kind'] = 'lower bound; uncovered edge bytes unknown'
        if result['counter_allocation_complete']:
            for index,point in enumerate(result['points'],1):
                observations = [device['observations'][index] for device in result['counters']]
                duration = observations[0]['scope_seconds']
                for column,series,reference in [(2,'Memory',8400),(3,'PCIe read',6*31.5076923077),(4,'PCIe write',6*31.5076923077)]:
                    rate = sum(observation['actual_counter_bytes'][column] for observation in observations)/duration/1e9
                    card['charts']['bandwidth'].append(dict(at=point['at_utc'],value=100*rate/reference,
                        series=series,kind=series,note=f"At least {rate:.2f} GB/s of retained counters · minimum device coverage {min(o['coverage_pct'] for o in observations):.3f}% · missing edge bytes unknown",href=link(evidence_path)))
        card['bandwidth_unknown'] = result['counter_errors']
        telemetry = job/'worker/telemetry.csv'
        grouped = {}
        with telemetry.open() as file:
            for row in csv.DictReader(file):
                if row['board_power_watts']:
                    key = int(float(row['monotonic_seconds']))
                    grouped.setdefault(key,{})[row['uuid']] = row
        for rows in grouped.values():
            if len(rows)!=6:
                continue
            at = max(row['utc'] for row in rows.values())
            if not (result['points'][0]['started_utc']<=at<=result['points'][-1]['at_utc']):
                continue
            card['charts']['power'].append(dict(at=at,value=sum(float(row['board_power_watts']) for row in rows.values()),
                series='Six boards',note='Sampled board power · productive loop · excludes CPU/RAM/PSU',href=link(telemetry)))
        measured_path = RESEARCH/f'baseline32k-{size}-SFT600-observer-query600-actual-readout-v{2 if size == "small" else 1}.json'
        measured = read(measured_path)
        if measured and measured.get('native_runtime_complete') and measured.get('observer_capture_complete'):
            latest_job = JOBS/measured['label']
            latest_summary = read(latest_job/'worker/summary.json')
            start = datetime.fromisoformat(latest_summary['observer']['t0_UTC'])
            bounds = measured['useful_FLOPs']['whole']
            latest_native = read(latest_job/'worker/result.json')
            energy = measured.get('original_native_loop_energy') or latest_native['measured_loop']
            card.update(average_mfu_pct=bounds['MFU_pct'],
                average_mfu_range=[bounds['MFU_lower_pct'], bounds['MFU_upper_pct']],
                productive_seconds=600, updates=energy['updates'],
                minute_measurement=measured['useful_FLOPs'],
                sustained_mfu={str(target): sustained_mfu_status(measured, target) for target in (10, 15, 20, 25)},
                counter_600_measurement=measured['counters'],
                common600_energy_joules=measured['common600_energy_joules'],
                common600_power_watts=measured['minutely_average_board_watts'],
                dependency=f'Ten-minute MFU is bounded at{bounds["MFU_lower_pct"]:.2f}–{bounds["MFU_upper_pct"]:.2f}%; individual minutes vary. The 25% target and training-quality checks remain unmet. Exact power for those same minutes is unknown.',
                board_energy_scope=measured['energy_scope'])
            card['evidence'].append(link(measured_path))
            card['average_power_watts'] = energy['joules']/energy['seconds']
            card['average_power_scope_seconds'] = energy['seconds']
            card['input_tokens_per_second'] = energy.get('input_tokens_per_second')
            if size == 'large':
                card['input_tokens_per_second'] = sum(row['actual_input_tokens'] for row in latest_native['per_rank'])*energy['updates']/energy['seconds']
            memory_pct = common600_memory_pct(measured['counters'])
            if memory_pct is not None:
                card['average_memory_pct'] = memory_pct
                card['memory_average_kind'] = 'common600 lower bound; straddling counter bytes bounded'
            for window in measured['useful_FLOPs']['windows']:
                b = window['full_six']
                at = (start+timedelta(seconds=60*(window['index']+1))).isoformat()
                card['charts']['mfu'].append(dict(at=at, value=b['MFU_pct'],
                    lower=b['MFU_lower_pct'], upper=b['MFU_upper_pct'], series='60-second MFU bounds',
                    note='Original common ten-minute interval · uncertain boundary work stays a range · quality pending', href=link(measured_path)))
                devices = [device['windows'][window['index']] for device in measured['counters']]
                if len(devices) == 6 and all(row['full_window_counter_coverage'] for row in devices):
                    for column, series, reference in [(0, 'Memory', 8400), (1, 'PCIe read', 6*31.5076923077), (2, 'PCIe write', 6*31.5076923077)]:
                        lo = 100*sum(row['DRAM_PCIe_read_write_GB_s_lower'][column] for row in devices)/reference
                        hi = 100*sum(row['DRAM_PCIe_read_write_GB_s_upper'][column] for row in devices)/reference
                        card['charts']['bandwidth'].append(dict(at=at, value=None, lower=lo, upper=hi,
                            series=series+' · 60-second bounds', note='All-six device counters · straddling samples bounded, no interpolation · PCIe endpoint reference', href=link(measured_path)))
            delta = RESEARCH/'baseline32k-large-attention-fused-direct-delta-readout-v1.json'
            if size == 'large' and delta.exists():
                card['evidence'].append(link(delta))
            latest_telemetry = latest_job/'worker/telemetry.csv'
            sampled = {}
            with latest_telemetry.open() as file:
                for row in csv.DictReader(file):
                    if row['board_power_watts'] and 0 <= datetime.fromisoformat(row['utc']).timestamp()-start.timestamp() <= 600:
                        sampled.setdefault(row['utc'][:19], {})[row['uuid']] = row
            for rows in sampled.values():
                if len(rows) == 6:
                    card['charts']['power'].append(dict(at=max(row['utc'] for row in rows.values()),
                        value=sum(float(row['board_power_watts']) for row in rows.values()), series='Six boards · latest samples',
                        note='Six readings in the same UTC second · host timestamps · sampled power, not exact minute energy', href=link(latest_telemetry)))
        if card['current_experiment'] == 'baseline32k-large-SFT-fusedKV-pilot-v1':
            card['dependency'] = 'One real 32K update is testing the fused attention-gradient kernel against retained native state. Full-update speed and state diagnostics are pending; no sustained gain is qualified.'
        pilot = RESEARCH/'baseline32k-large-SFT-fusedKV-pilot-actual-readout-v1.json'
        if size == 'large' and read(pilot):
            card['evidence'].append(link(pilot))
            moments = RESEARCH/'baseline32k-large-SFT-fusedKV-pilot-firstmoment-diagnostic-v1.json'
            if moments.exists():
                card['evidence'].append(link(moments))
            card['dependency'] = 'The fused kernel completed a real update. First-step state checks remain held; nearly all changed update signs involve moments close to zero. Sustained MFU and training quality are still unverified.'
        local = JOBS/'baseline32k-small-SFT-native-window8166-AD102-v1/worker/local8166.result.json'
        local_result = read(local)
        if size == 'small' and local_result:
            card['evidence'].append(link(local))
            card['dependency'] = 'The local-window operation closely matches the original outputs and gradients. Both exceed the same absolute accuracy bounds; a separate short speed diagnostic is next. This historical 8K operation supplies no 32K MFU gain.'
            timing_job = JOBS/'baseline32k-small-SFT-native-window8166-timing-AD102-v1'
            timing_result = read(timing_job/'worker/local8166.result.json')
            timing_receipt = read(timing_job/'receipt.json')
            if timing_receipt and timing_receipt['exit_code'] == 0 and timing_result and timing_result.get('timing'):
                timing = timing_result['timing']
                card['provisional_operation'] = dict(at_utc=timing_receipt['finished_utc'],
                    speedup=timing['speedup_provisional'],milliseconds=timing['median_total_ms'],
                    cohort='Historical8166 local attention FW+input VJP only; GPU2; no32K MFU or training gain',
                    numerical_qualified=False,pilot_quality_qualified=False,
                    href=link(timing_job/'worker/local8166.result.json'))
                card['evidence'].append(card['provisional_operation']['href'])
                card['dependency'] = f'Local attention measured{timing["speedup_provisional"]:.1f}× faster on the retained 8K operation. Its absolute accuracy checks remain held. An actual 32K training pilot is next; no sustained MFU gain is qualified.'
        if size == 'small':
            pilot_job = JOBS/'baseline32k-small-SFT-native-window32K-pilot-v1'
            pilot = read(pilot_job/'worker/window-pilot.json')
            pilot_receipt = read(pilot_job/'receipt.json')
            if pilot and pilot_receipt:
                card['provisional_training_pilot'] = dict(at_utc=pilot_receipt['finished_utc'],
                    step_seconds=[row['candidate_step_seconds'] for row in pilot['per_rank']],
                    comparison_passed=pilot['passed'],numerical_qualified=False,training_quality_qualified=False,
                    sustained_MFU=None,href=link(pilot_job/'worker/window-pilot.json'),
                    scope='One real32K reset/Adam1; native reference timing was profiled; no comparable or sustained gain.')
                card['evidence'].append(card['provisional_training_pilot']['href'])
                card['dependency'] = 'The 32K pilot completed real updates at about15 seconds each, but failed gradient and optimizer comparisons. Retained-input diagnosis is next; no qualified sustained gain.'
            diagnostic = JOBS/'baseline32k-small-SFT-local32K-window-diagnostic-AD102-v2'
            diagnostic_result = read(diagnostic/'worker/window32k.result.json')
            if diagnostic_result and diagnostic_result.get('native_agreement_pass'):
                card['evidence'].append(link(diagnostic/'worker/window32k.result.json'))
                card['dependency'] = 'The retained 32K attention operation closely matches original outputs and complete gradients. The full training pilot still fails; locating its first gradient divergence is next. No qualified sustained gain.'
    for card,size,dependency in [(cards[2],'small','Task46\'s five paid attempts are validated for reuse, all reward 0. Attempt5 has not run; a continuation is being prepared. No learner update or complete-cycle MFU is available.'),
                                  (cards[3],'large','The normalization diagnostic still failed the score correspondence limits on all six retained calls. No backward or optimizer step ran. A comparison of output-head arithmetic on identical hidden states is being prepared. Complete-cycle MFU remains unknown.')]:
        card.update(status='No qualified complete-cycle result yet',dependency=dependency,
            current_experiment=next((label for label in queue.get('running',[]) if f'{size}-grpo' in label),None),
            next_prepared_experiment=next((label for label in queue.get('pending',[]) if f'{size}-grpo' in label),None))
    cards[2]['evidence'] = [link(JOBS/'baseline32k-small-grpo-TRAIN46-fullcycle-v10/worker/full-cycle-parent.json'),
        link(JOBS/'baseline32k-small-grpo-TRAIN46-fullcycle-v10/receipt.json'),
        link(RESEARCH/'baseline32k-small-grpo-cycle-failure-readout-v10.json'),
        link(RESEARCH/'baseline32k-small-grpo-task46-native-attempt4-readout-v1.json'),
        link(RESULTS/'baseline32k-small-grpo-task46-prefix-v1/result.json')]
    if cards[2]['current_experiment'] == 'baseline32k-small-grpo-TRAIN46-fullcycle-v11':
        cards[2]['dependency'] = 'The original sixth attempt is running; five paid attempts retain their original rewards and identities. No learner update or complete-cycle MFU is available yet.'
        cards[2]['evidence'].append(link(RESEARCH/'baseline32k-small-grpo-cycle-review-v11.json'))
    completed = RESEARCH/'baseline32k-small-grpo-task46-cycle11-readout-v1.json'
    if completed.exists():
        cards[2]['dependency'] = 'Task46 completed all six attempts with zero rewards. GRPO correctly skipped the update; no qualified complete-cycle training MFU is available. Whole-cycle time across the earlier interruption is unknown.'
        cards[2]['evidence'].append(link(completed))
    task47 = RESULTS/'baseline32k-small-grpo-task47-controls-v2/result.json'
    task47_result = read(task47)
    if task47_result and task47_result.get('passed'):
        cards[2]['dependency'] = 'Task46 had zero rewards and correctly skipped its update. Task47 reference and empty-patch controls now pass; the fresh actor/learner continuation is being prepared. No qualified complete-cycle training MFU yet.'
        cards[2]['evidence'].append(link(task47))
    if cards[2]['current_experiment'] == 'baseline32k-small-grpo-TRAIN47-fullcycle-v12':
        cards[2]['dependency'] = 'A fresh task47 cycle is running with six original attempts and actual behavior scores. Genuine learner updates and complete-cycle qualification remain pending.'
    completed = RESEARCH/'baseline32k-small-grpo-task47-cycle12-readout-v1.json'
    cycle = read(completed)
    if cycle and cycle.get('operational_cycle_complete'):
        cards[2]['dependency'] = 'Task47 completed in18.1 minutes with six zero rewards and no learner update. The original score comparison also fails. The next eligible training task is being prepared; no qualified complete-cycle result yet.'
        cards[2]['evidence'].append(link(completed))
    cards[3]['evidence'] = [link(RESEARCH/'baseline32k-large-grpo-cycle-parent-complete-handoff-v2/handoff_result.json'),
        link(JOBS/'baseline32k-large-grpo-original-first-parallel-wave-cost-screen-v6/receipt.json'),
        link(RESEARCH/'baseline32k-large-grpo-cycle-cost6-parity-readout-v1.json'),
        link(RESEARCH/'baseline32k-large-grpo-norm9-q-readout-v1.json')]
    prepared = RESEARCH/'baseline32k-large-grpo-cycle-cost-screen-PREP-v10.json'
    if prepared.exists() and not (JOBS/'baseline32k-large-grpo-original-first-wave-common-hidden-head-q-diagnostic-v10').exists():
        cards[3]['next_prepared_experiment'] = 'baseline32k-large-grpo-original-first-wave-common-hidden-head-q-diagnostic-v10'
        cards[3]['evidence'].append(link(prepared))
    completed = RESEARCH/'baseline32k-large-grpo-common-hidden-head-readout-v1.json'
    if completed.exists():
        cards[3]['dependency'] = 'The head batch-size and FP32 reference check could not explain the learner/rollout score mismatch. A retained-input model-body check is being prepared. No learner update or qualified complete-cycle MFU is available.'
        cards[3]['evidence'].append(link(completed))
    body_readouts = [(p, read(p)) for p in RESEARCH.glob('baseline32k-large-grpo-native-body-replay-readout-v*.json')]
    body_readouts = [(p, r) for p, r in body_readouts if r and r.get('actual_finished_UTC')]
    if body_readouts:
        path, body = max(body_readouts, key=lambda pair: pair[1]['actual_finished_UTC'])
        cards[3]['evidence'].append(link(path))
        if body.get('native_q') is None:
            cards[3]['dependency'] = 'The retained-input diagnostic stopped during setup and produced no score or hidden-state measurement. A setup repair is prepared; complete-cycle training MFU remains unknown.'
        elif body.get('historical_q_reproduced') is False:
            cards[3]['dependency'] = 'The cold-cache replay produced a score and hidden-state measurement, but did not reproduce the original rollout score. Cache and chunk correspondence is the next check; complete-cycle training MFU remains unknown.'
        elif body.get('historical_q_reproduced') is True:
            cards[3]['dependency'] = 'Matching prefix-cache reuse reproduced the original rollout score and full output-logit row. The learner hidden state still differs; the first layer divergence is the next check. No qualified complete-cycle training MFU yet.'
    auxiliary = RESEARCH/'baseline32k-large-grpo-native-first-layer-readout-v4.json'
    if auxiliary.exists():
        cards[3]['evidence'].append(link(auxiliary))
        cards[3]['dependency'] = 'The extra-output diagnostic changed the rollout result, so its layer comparison was rejected. A check of the existing GPU cache is next; complete-cycle training MFU remains unknown.'
    cache = RESEARCH/'baseline32k-large-grpo-native-KV-readout-v1.json'
    cache_result = read(cache)
    if cache_result and cache_result.get('layer_attribution_admitted'):
        cards[3]['evidence'].append(link(cache))
        cards[3]['dependency'] = 'Reading the existing GPU cache preserved the original rollout result. Comparing its values with the full learner input is next; no qualified complete-cycle training MFU yet.'
    learner = JOBS/'baseline32k-large-grpo-original-first-wave-passive-learner-KV-q-diagnostic-v12/receipt.json'
    learner_result = read(learner)
    if learner_result and learner_result['exit_code'] != 0:
        cards[3]['evidence'].append(link(learner))
        cards[3]['dependency'] = 'The learner comparison stopped at an attention-backend setup guard before producing values. Its binding is being corrected against the actual loader; complete-cycle training MFU remains unknown.'
    learner = RESEARCH/'baseline32k-large-grpo-cycle-cost-screen-readout-v13.json'
    learner_result = read(learner)
    if learner_result and learner_result.get('native_vs_learner_KV_comparison_admitted'):
        cards[3]['evidence'].append(link(learner))
        cards[3]['dependency'] = 'The learner reproduced the earlier score and revealed differences before attention. The original score check still fails; no learner update or qualified complete-cycle training MFU yet.'
    norm = RESEARCH/'baseline32k-large-grpo-layer0-norm-endpoint-readout-v1.json'
    if norm.exists():
        cards[3]['evidence'].append(link(norm))
        cards[3]['dependency'] = 'A retained-row check found different BF16 rounding between normalization implementations. The full score mismatch remains unresolved; no qualified complete-cycle training MFU yet.'
    native_seam = RESEARCH/'baseline32k-large-grpo-layer0-attention-seam-native-readout-v2.json'
    if read(native_seam):
        cards[3]['evidence'].append(link(native_seam))
        cards[3]['dependency'] = 'The passive inference capture reproduced the original rollout. The paired learner capture and retained-input accuracy analysis are next; no qualified complete-cycle result yet.'
    paired = RESEARCH/'baseline32k-large-grpo-layer0-attention-seam-paired-readout-v3.json'
    if paired.exists():
        cards[3]['evidence'].append(link(paired))
        cards[3]['dependency'] = 'Both captures reproduce their original controls. Layer0 output drift is comparable to small input differences; the full score mismatch remains unresolved. No qualified complete-cycle result yet.'
    reference = RESEARCH/'baseline32k-large-grpo-layer0-attention-seam-CPU-reference-readout-v1.json'
    if reference.exists():
        cards[3]['evidence'].append(link(reference))
        cards[3]['dependency'] = 'The retained layer0 accuracy check supports input drift, but the score mismatch still changes the training objective. A passive comparison through all layers is being prepared. No qualified complete-cycle result yet.'
    depth = RESEARCH/'baseline32k-large-grpo-depth-sweep-native-readout-v1.json'
    if depth.exists():
        cards[3]['evidence'].append(link(depth))
        cards[3]['dependency'] = 'The diagnostic preserved the original rollout and captured50 local layers; a global-cache page assumption prevented the other10 captures. The corrected diagnostic is next. No qualified complete-cycle result yet.'
    depth_pair = RESEARCH/'baseline32k-large-grpo-depth-sweep-paired-readout-v2.json'
    if depth_pair.exists():
        cards[3]['evidence'].append(link(depth_pair))
        cards[3]['dependency'] = 'Both captures reproduce their controls through all60 layers. Drift grows sharply at local attention layers21 and25; their full attended inputs are the next check. The original score gate still fails; no qualified complete-cycle result yet.'
    window_pair = RESEARCH/'baseline32k-large-grpo-depth-window-paired-readout-v2.json'
    window_reference = RESEARCH/'baseline32k-large-grpo-depth-window-CPU-reference-readout-v1.json'
    if window_pair.exists() and window_reference.exists():
        cards[3]['evidence'] += [link(window_pair),link(window_reference)]
        cards[3]['dependency'] = 'The attention calculation closely matches its own input reference. Differences in earlier cached keys and values explain most of the observed drift; their origin is the next check. The original score gate still fails; no qualified complete-cycle result yet.'
    completed = RESEARCH/'baseline32k-large-grpo-past-row-stage-localization-readout-v1.json'
    if completed.exists():
        cards[3]['dependency'] = 'The mismatch grows sharply at layer20 on an earlier token. Its full attended inputs are the next check. Original score comparisons still fail; no qualified complete-cycle result yet.'
    local20 = RESEARCH/'baseline32k-large-grpo-past-row-window20-CPU-reference-readout-v1.json'
    if local20.exists():
        cards[3]['evidence'].append(link(local20))
        cards[3]['dependency'] = 'Layer20 attention agrees with its own input reference. Earlier key/value differences dominate the score mismatch. Test and compare the Unsloth learner path next. Original score checks still fail; no qualified complete-cycle result yet.'
        cards[3]['evidence'].append(link(completed))
    admission_failure = RESEARCH/'baseline32k-large-grpo-layer0-attention-seam-learner-admission-failure-v1.json'
    if admission_failure.exists():
        cards[3]['evidence'].append(link(admission_failure))
    checkpoint = RESEARCH/'baseline32k-small-SFT-checkpoint-ablation-recovery-readout-v1.json'
    if checkpoint.exists():
        cards[0]['evidence'].append(link(checkpoint))
        cards[0]['dependency'] = 'Saved gradients recovered after a report-writing failure. Changing checkpoint replay still fails numerical checks; the faster training candidate remains unqualified.'
    functional = RESEARCH/'baseline32k-unsloth-GRPO-functional-v1-actual-readout-v1.json'
    if functional.exists():
        cards[2]['evidence'].append(link(functional))
        cards[2]['dependency'] = 'The separate Unsloth reference loaded its model and trainer, then failed before rewards or updates on a prompt-processing error. Repairing that compatibility issue is next; no qualified complete-cycle result yet.'
    functional_pass = RESEARCH/'baseline32k-unsloth-GRPO-functional-v2-actual-readout-v1.json'
    if functional_pass.exists():
        cards[2]['evidence'].append(link(functional_pass))
        cards[2]['dependency'] = 'The separate Unsloth reference completed a genuine update after a prompt compatibility repair. Native 32K actor–learner agreement and sustained utilization remain unverified; no qualified complete-cycle result yet.'
    task49 = RESULTS/'baseline32k-small-grpo-task49-controls-v2/result.json'
    if (read(task49) or {}).get('passed'):
        cards[2]['evidence'].append(link(task49))
        cards[2]['dependency'] = 'Unsloth completed a separate genuine update. Task49 grader checks pass; a fresh native cycle is being prepared. Native score agreement and sustained utilization remain unverified; no qualified complete-cycle result yet.'
    fa4 = RESEARCH/'baseline32k-small-sft-fa4-local32k-readout-v1.json'
    fa4_result = read(fa4)
    if fa4_result:
        cards[0]['evidence'].append(link(fa4))
        cards[0]['dependency'] = 'FlashAttention 4 runs on the RTX 5090, but backward accuracy checks fail. Investigating before training integration; no qualified sustained gain.'
    fa2 = RESEARCH/'baseline32k-small-sft-fa2-local32k-actual-readout-v1.json'
    if read(fa2):
        cards[0]['evidence'].append(link(fa2))
    pad32 = RESEARCH/'baseline32k-small-sft-fa4-pad32-actual-rejection-v1.json'
    if read(pad32):
        cards[0]['evidence'].append(link(pad32))
        cards[0]['dependency'] = 'FA4 padding failed backward checks and produced gradients on future rows. FA2 has much smaller errors, but numerical and training checks remain pending; no verified sustained gain.'
    mask_fix = RESEARCH/'baseline32k-fa4-sm120-mask-actual-readout-v1.json'
    if read(mask_fix):
        cards[0]['evidence'].append(link(mask_fix))
        cards[0]['dependency'] = 'The attention mask fix removed the future-row gradient leak. Coordinate checks and whole-training gradients remain unresolved; no verified sustained gain.'
    native49 = JOBS/'baseline32k-small-grpo-TRAIN49-fullcycle-v13'
    if (native49/'job.json').exists():
        cards[2]['evidence'].append(link(native49/'job.json'))
        cards[2]['dependency'] = 'The native task49 cycle has been dispatched with original rewards and score checks. A genuine qualified learner update is still unknown; no qualified complete-cycle result yet.'
    native49_readout = RESEARCH/'baseline32k-small-grpo-cycle13-actual-readout-v1.json'
    if read(native49_readout):
        cards[2]['evidence'].append(link(native49_readout))
        cards[2]['dependency'] = 'The task49 cycle finished with zero rewards and no learner update. Score agreement failed; no qualified complete-cycle result yet.'
    inference = RESEARCH/'baseline32k-vllm-batch-readout-v1.json'
    inference_failure = RESEARCH/'baseline32k-vllm-batch-root-startup-failure-v1.json'
    for path in (inference,inference_failure):
        if read(path):
            cards[3]['evidence'].append(link(path))
    inference_profile = RESEARCH/'baseline32k-vllm-batch-actual-readout-v3.json'
    if read(inference_profile):
        cards[3]['evidence'].append(link(inference_profile))
    measured = read(RESEARCH/'baseline32k-small-grpo-cycle-graph-data-v5.json')
    if measured:
        card = cards[2]
        card.update(status='No qualified complete-cycle result yet · GPUs0+2 only',
            measurement_scope=measured['measurement_scope'],
            measured_job_seconds=measured['current_job_parent_seconds'],
            average_power_watts=measured['board_energy']['mean_gpu_board_watts'],
            board_energy_joules=measured['board_energy']['joules'],
            board_energy_scope=measured['board_energy_scope'],
            power_scope='GPUs0+2 · fresh task40 cycle',power_reference_watts=1025,
            memory_average_kind='current-job lower bound; unsampled intervals unknown',
            average_memory_pct=100*sum(row['current_job_mean_gb_s_lower_bound'][2]
                for row in measured['per_board_averages'].values())/2800,
            bandwidth_coverage=measured['per_board_averages'],
            unsampled_reserved_GPUs=measured['unsampled_GPU_indices'])
        card['evidence'].append(link(RESEARCH/'baseline32k-small-grpo-cycle-graph-data-v5.json'))
        power = {}
        for gpu,points in measured['board_power_points'].items():
            for point in points:
                power.setdefault(point['at_utc'][:19],{})[gpu] = point
        for rows in power.values():
            if len(rows)==2:
                card['charts']['power'].append(dict(at=max(p['at_utc'] for p in rows.values()),
                    value=sum(p['board_watts'] for p in rows.values()),series='GPUs0+2',
                    note='Fresh task40 cycle · includes waits/audit/zero-variance skip · other four reserved boards unknown',
                    href=link(JOBS/measured['job']/'worker/telemetry.csv')))
        for gpu,points in measured['bandwidth_points'].items():
            buckets = {}
            for point in points:
                key = (point.get('phase','gap'),point['at_utc'][:19])
                buckets.setdefault(key,[]).append(point)
            for rows in buckets.values():
                last = rows[-1]
                for field,series in [('DRAM_reference_pct','Memory'),
                        ('PCIe_read_reference_pct','PCIe read'),('PCIe_write_reference_pct','PCIe write')]:
                    duration = sum(p.get('seconds',0) for p in rows)
                    value = (sum(p[field]*p['seconds'] for p in rows)/duration
                        if duration and all(p.get(field) is not None for p in rows) else None)
                    card['charts']['bandwidth'].append(dict(at=last['at_utc'],value=value,
                        series=series+' GPU'+gpu,
                        note='Sampled intervals only · '+last.get('phase','unknown gap')+' · gaps unknown · fresh task40 cycle',
                        href=link(Path(last['evidence'])) if 'evidence' in last
                            else link(RESEARCH/'baseline32k-small-grpo-cycle-graph-data-v5.json')))
        card['charts']['bandwidth'].sort(key=lambda point:point['at'])
    for version in (5,7):
        measured_path = RESEARCH/f'baseline32k-large-grpo-cycle-graph-data-v{version}.json'
        measured = read(measured_path)
        if measured:
            card = cards[3]
            card.update(status='No qualified complete-cycle result yet · collection measured',
                measurement_scope=measured['bandwidth_scope'],
                measured_job_seconds=measured['parent_process_seconds'],
                average_power_watts=sum(row['mean_board_watts']
                    for row in measured['board_energy_per_gpu'].values()),
                board_energy_joules=measured['six_board_energy_joules'],
                board_energy_scope=measured['board_energy_scope'],
                power_scope='GPUs0–5 · latest collection only',
                memory_average_kind='collection lower bound; unsampled intervals unknown',
                average_memory_pct=100*sum(row['whole_parent_mean_gb_s_lower_bound']['DRAM_gb_s']
                    for row in measured['per_board_averages'].values())/8400,
                bandwidth_coverage=measured['per_board_averages'])
            card['evidence'] += [link(measured_path),
                link(JOBS/measured['job']/'receipt.json')]
            power, bandwidth = {}, {}
            for gpu,trace in measured['board_power_points'].items():
                for point in trace['points']:
                    power.setdefault(point['at_utc'],{})[gpu] = point
            for at,rows in sorted(power.items()):
                if len(rows)==6:
                    card['charts']['power'].append(dict(at=at,
                        value=sum(p['board_watts'] for p in rows.values()),series='Six boards · collection '+str(version),
                        note='Collection only · sampled board power includes startup, waits and cleanup',
                        href=link(JOBS/measured['job']/'worker/telemetry.csv')))
            for gpu,trace in measured['bandwidth_points'].items():
                for epoch in trace['epochs']:
                    for point in epoch['points']:
                        bandwidth.setdefault(point['at_utc'],{})[gpu] = point
            for at,rows in sorted(bandwidth.items()):
                for field,series,reference in [('DRAM_gb_s','Memory',8400),
                        ('PCIe_read_gb_s','PCIe read',6*31.5076923077),
                        ('PCIe_write_gb_s','PCIe write',6*31.5076923077)]:
                    complete = len(rows)==6 and all(row.get(field) is not None for row in rows.values())
                    value = 100*sum(row[field] for row in rows.values())/reference if complete else None
                    card['charts']['bandwidth'].append(dict(at=at,value=value,series=series+' · collection '+str(version),
                        note='Collection only · sum of six duration-weighted sampled bins · missing intervals unknown',
                        href=link(measured_path)))
    latest_cycle = read(native49_readout)
    if latest_cycle:
        energy = latest_cycle['board_energy']
        cards[2].update(average_power_watts=energy['mean_board_watts'],
            board_energy_joules=energy['joules'],board_energy_scope=energy['scope'],
            power_scope='Task49 · GPUs0+2 · interval average · zero learner updates')
        cards[2]['charts']['power'].append(dict(at=latest_cycle['finished_utc'],
            value=energy['mean_board_watts'],series='Task49 · selected-board interval average',
            note='GPU0+2 boards averaged over '+str(round(energy['measurement_seconds'],3))+'s; includes waits; whole-job/all-six energy unknown; no learner update',
            href=link(native49_readout)))
    activities = []
    for directory in sorted(JOBS.glob('baseline32k-*')):
        spec, launch, receipt = [read(directory/n) for n in ('job.json','launch.json','receipt.json')]
        if not spec:
            continue
        validation_failed = directory.name == 'baseline32k-small-SFT-FA4-local32K-SM120-v1' and fa4_result and not fa4_result['operation_numerical_qualified']
        validation_held = (directory.name == 'baseline32k-small-SFT-FA2-local32K-AD102-v2' and read(fa2)) or (directory.name == 'baseline32k-small-SFT-FA4-private-mask-pad32-SM120-v1' and read(mask_fix))
        suffix = ' · numerical validation failed' if validation_failed else ' · executed; numerical qualification held' if validation_held else ''
        if receipt and receipt.get('reason') == 'host_reboot_orphan_reconciled':
            suffix += ' · host reboot interrupted; displayed time is recovery check, exact stop time unknown'
        controlled_stop = directory.name == 'baseline32k-unsloth-GRPO-reference-v5' and read(RESEARCH/'baseline32k-parallel-stop-checkpoint-validation-v1.json')
        if controlled_stop:
            suffix += ' · stopped for parallel allocation; 33 updates and trained checkpoint retained'
        activities.append(dict(label=directory.name+suffix,at=(receipt or {}).get('finished_utc') or (launch or {}).get('started_utc'),
            status=('validation' if controlled_stop else 'completed' if receipt['exit_code']==0 and not validation_failed else 'failed') if receipt else ('running' if launch else 'prepared'),
            href=link(directory/('receipt.json' if receipt else 'job.json'))))
    if read(inference_failure):
        activities.append(dict(label='vLLM batch profile: earlier-boot authorization rejected before dispatch; failure time unknown',
            at=None,status='failed',href=link(inference_failure)))
    mirage = RESEARCH/'baseline32k-mirage-rmsnorm-operation-HELD-v1.json'
    if read(mirage):
        activities.append(dict(label='Mirage kernel preparation and CPU checks; GPU performance remains unknown',
            at=read(mirage)['created_utc'],status='prepared',href=link(mirage)))
    if admission_failure.exists():
        activities.append(dict(label='Large GRPO learner admission failed before GPU dispatch; exact failure time unknown',
            at=None,status='failed',href=link(admission_failure)))
    for version in (1,2,3):
        install_path = RESEARCH/f'baseline32k-unsloth-package-install-v{version}.json'
        install = read(install_path)
        if install:
            activities.append(dict(label=f'Separate Unsloth reference: isolated package installation {version}',
                at=install.get('finished_UTC'),status='completed' if install['passed'] else 'failed',
                href=link(install_path)))
    compatibility_path = RESEARCH/'baseline32k-unsloth-CPU-compatibility-controller-v1.json'
    compatibility = read(compatibility_path)
    if compatibility:
        activities.append(dict(label='Separate Unsloth reference: CPU imports and tensor check; GPU model readiness unknown',
            at=compatibility.get('finished_UTC'),status='completed' if compatibility['passed'] else 'failed',
            href=link(compatibility_path)))
    interrupted_path = RESEARCH/'baseline32k-unsloth-GRPO-reference-interrupted-readout-v1.json'
    interrupted = read(interrupted_path)
    if interrupted:
        cards[2]['evidence'].append(link(interrupted_path))
        activities.append(dict(label='Separate Unsloth 4K reference: 60 completed steps retained after reboot; terminal quality unknown',
            at=interrupted['created_UTC'],status='validation',href=link(interrupted_path)))
    closed_reference = RESEARCH/'baseline32k-unsloth-GRPO-reference-readout-v5.json'
    if read(closed_reference):
        cards[2]['evidence'].append(link(closed_reference))
    closed_reference = RESEARCH/'baseline32k-unsloth-GRPO-reference-closed-readout-v6.json'
    if read(closed_reference):
        cards[2]['evidence'].append(link(closed_reference))
    for card, size, version in [(cards[2], 'E2B', 8), (cards[3], 'large', 12)]:
        recent = RESEARCH/f'baseline32k-unsloth-{size}-parallel-readout-v{version}.json'
        if read(recent):
            card['evidence'].append(link(recent))
            card['status'] = 'No qualified complete-cycle result yet'
            card['dependency'] = ('The latest pilot reached learner loss, but the monitoring guard rejected unused CPU padding metadata. '
                'A source-reviewed correction preserves the loss math; genuine learner updates are the next check. '
                'The completed 4K reference is a separate workload; sustained 32K MFU remains unknown.')
            if read(recent).get('status') == 'PASS_FUNCTIONAL_PILOT_ONLY':
                card['dependency'] = ('Two learner callbacks completed with a verified positive-learning-rate parameter update. '
                    'A generation profile and isolated ten-minute baseline are next. '
                    'Actual context occupancy was below 32K; sustained MFU and training quality remain unknown.')
    phase_reference = RESEARCH/'baseline32k-unsloth-GRPO-reference-phase-readout-v6.json'
    if read(phase_reference):
        cards[2]['evidence'].append(link(phase_reference))
    for card, size, version in [(cards[2], 'E2B', 10), (cards[3], 'large', 13)]:
        trace_readout = RESEARCH/f'baseline32k-unsloth-{size}-generation-profiletrace-readout-v{version}.json'
        if read(trace_readout):
            card['evidence'].append(link(trace_readout))
    for card, size, version in [(cards[2], 'E2B', 12), (cards[3], 'large', 14)]:
        label = f'baseline32k-unsloth-{size}-copy-profile-v{version}'
        result_path = RESULTS/label/'reference.json'
        result = read(result_path)
        closed = read(JOBS/label/'receipt.json')
        if not result or not closed or not result.get('closed'):
            continue
        card['evidence'].append(link(result_path))
        if result.get('passed'):
            card['dependency'] = ('The warmed generation pilot completed two learner callbacks and a genuine update. '
                'Actual episodes were shorter than 32K; sustained MFU and training quality remain unknown. '
                'The separate real 32K attention repair pilot now has a verified learner update.')
        profile = result.get('generation_profile', {})
        if profile.get('profiling_status') == 'FAIL':
            activities.append(dict(label=f'{size} generation capture failed its preset size limit; native learner outcome is separate',
                at=closed.get('finished_utc'), status='failed', href=link(result_path)))
        for suffix in ('copy-profile-closed-readout', 'generation-profiletrace-readout'):
            evidence = RESEARCH/f'baseline32k-unsloth-{size}-{suffix}-v{version}.json'
            if read(evidence):
                card['evidence'].append(link(evidence))
    for version in (7, 8):
        repair_path = RESEARCH/f'baseline32k-foreign-LongBench-attention-repair-closed-readout-v{version}.json'
        repair = read(repair_path)
        if repair:
            cards[2]['evidence'].append(link(repair_path))
            if version == 8:
                cards[2]['dependency'] = ('A separate LongBench 32K pilot completed a verified learner update. '
                    'Its controlled sustained baseline is the next qualification; MFU, bandwidth and quality remain unknown.')
    sustained_readout = RESEARCH/'baseline32k-foreign-LongBench-small-sustained900-closed-readout-v8.json'
    if read(sustained_readout):
        cards[2]['evidence'].append(link(sustained_readout))
        cards[2]['dependency'] = ('The separate LongBench 15-minute baseline finished. All measured cycles had zero reward signal; '
            'its verified learner update occurred before the window. Sustained useful MFU remains unqualified.')
    memory_failure = RESEARCH/'baseline32k-large-native-placement-observer-closed-readout-v1.json'
    if read(memory_failure):
        cards[3]['evidence'].append(link(memory_failure))
        cards[3]['dependency'] = ('The separate 32K pilot passed placement, then exceeded its GPU memory guard. '
            'Native CUDA OOM and learner fit remain unknown. A grouped-attention kernel screen is prepared.')
    for card in cards[2:4]:
        kernel_proposal = RESEARCH/'baseline32k-D512-GQA-decode-PREP-v1.json'
        if read(kernel_proposal):
            card['evidence'].append(link(kernel_proposal))
    kernel_failure = RESEARCH/'baseline32k-D512-GQA-decode-closed-readout-v1.json'
    if failure := read(kernel_failure):
        for job in failure['jobs']:
            activities.append(dict(label='Grouped decode screen: helper library failed to load before kernel compilation',
                at=job['queue']['finished_utc'], status='failed', href=link(kernel_failure)))
        for card in cards[2:4]:
            card['evidence'].append(link(kernel_failure))
    for name, label in [('baseline32k-D512-GQA-decode-closed-readout-v2.json', 'Grouped decode primitive'),
                        ('baseline32k-D512-GQA-decode-BF16P-closed-readout-v3.json', 'BF16 grouped decode and cache-layout primitive'),
                        ('baseline32k-D512-prealigned-bool-bias-closed-readout-v1.json', 'Prealigned mask primitive')]:
        evidence = RESEARCH/name
        if result := read(evidence):
            for job in result['jobs']:
                activities.append(dict(label=label+' numerical checks '+('passed' if job['qualified_operation'] else 'failed')+'; model integration and sustained MFU remain unqualified',
                    at=job['queue']['finished_utc'], status='validated' if job['qualified_operation'] else 'failed', href=link(evidence)))
            for card in cards[2:4]:
                card['evidence'].append(link(evidence))
    prefill_path = RESEARCH/'baseline32k-large-first-prefill-v2-closed-readout-v1.json'
    if prefill := read(prefill_path):
        activities.append(dict(label='Large native B2 31K prefill: local attention allocator OOM, then GPU memory guard; no completed generation or learner update',
            at=prefill['queue']['finished_utc'], status='failed', href=link(prefill_path)))
        cards[3]['evidence'].append(link(prefill_path))
        cards[3]['dependency'] = ('The native B2 31K probe recorded allocator OOM before global attention, '
            'then exceeded its memory guard. Block-local temporary allocations need qualification; '
            'a complete-cycle baseline and sustained useful MFU remain unknown.')
    for name, label in [('baseline32k-TP4-packed-LoRA-operation-closed-readout-v1.json', 'Packed-weight shard forward/gradient checks passed; distributed execution and optimizer remain unqualified'),
                        ('baseline32k-large-banded-prefill-operation-closed-readout-v2.json', 'Block-local attention forward/gradient checks passed; full 31K fit remains unqualified'),
                        ('baseline32k-TP4-current-fabric-closed-readout-v5.json', 'Collective values passed, but observed NCCL connections used host shared memory; direct GPU transport remains unqualified')]:
        evidence = RESEARCH/name
        if result := read(evidence):
            activities.append(dict(label=label, at=result['queue']['finished_utc'], status='validated', href=link(evidence)))
            cards[3]['evidence'].append(link(evidence))
    learner_path = RESEARCH/'baseline32k-foreign-group8-cost-v6-closed-audit-v3.json'
    if read(learner_path):
        cards[3]['evidence'].append(link(learner_path))
        cards[3]['dependency'] = ('The separate G8 pilot returned eight rollouts, then its first learner hit a native global-attention OOM. '
            'No learner update completed. Local attention numerics passed; full 31K fit and direct collective routing are the next gates.')
    direct_path = RESEARCH/'baseline32k-TP4-current-fabric-closed-readout-v7.json'
    if direct := read(direct_path):
        activities.append(dict(label='Four-GPU BF16/FP32 collectives passed with finalized direct P2P/CUMEM ring transport; full-model speed and MFU remain unqualified',
            at=direct['queue_receipt']['finished_utc'], status='validated', href=link(direct_path)))
        cards[3]['evidence'].append(link(direct_path))
    long_path = RESEARCH/'baseline32k-large-banded-prefill-long-shape-closed-readout-v2.json'
    if long_result := read(long_path):
        activities.append(dict(label='B2 31K local attention matched native output and saved 10.99 GiB of temporary allocation; whole-model and sustained MFU remain unqualified',
            at=long_result['queue']['finished_utc'], status='validated', href=link(long_path)))
        cards[3]['evidence'].append(link(long_path))
        cards[3]['dependency'] = ('Full 31K local attention now passes forward agreement on SM89 and the four-GPU ring uses direct P2P. '
            'Next: SM120 long-shape fit, distributed shard gradients and bounded model integration. '
            'No qualified complete-cycle result yet.')
    sm120_path = RESEARCH/'baseline32k-large-banded-prefill-long-shape-GPU1-closed-readout-v1.json'
    if sm120 := read(sm120_path):
        activities.append(dict(label='B2 31K local attention also matched native forward on SM120 with 10.99 GiB less temporary allocation; backward and model quality remain unqualified',
            at=sm120['queue']['finished_utc'], status='validated', href=link(sm120_path)))
        cards[3]['evidence'].append(link(sm120_path))
        cards[3]['dependency'] = ('Full 31K local-attention forward agreement and memory relief now passed on SM89 and SM120; the four-GPU ring uses direct P2P. '
            'Distributed gradients and whole-model first-prefill capacity are queued. No qualified complete-cycle result yet.')
    shard_failure_path = RESEARCH/'baseline32k-TP4-packed-LoRA-distributed-operation-closed-readout-v2.json'
    if shard_failure := read(shard_failure_path):
        activities.append(dict(label='Four-rank shard screen exceeded its 8 GiB host RAM limit before rank results; unchanged arithmetic is queued with 16 GiB',
            at=shard_failure['queue']['finished_utc'], status='failed', href=link(shard_failure_path)))
        cards[3]['evidence'].append(link(shard_failure_path))
    guard_audit_path = RESEARCH/'baseline32k-large-native-calibration-first-learner-guard-audit-v3.json'
    if read(guard_audit_path):
        cards[3]['evidence'].append(link(guard_audit_path))
    calibrated_path = RESEARCH/'baseline32k-small-calibrated-phase-closed-readout-v1.json'
    if calibrated := read(calibrated_path):
        cards[2]['evidence'].append(link(calibrated_path))
        curves = RESEARCH/'rl32k_extra_models_20261012/readout_v5/gemma4_e2b_calibrated_sustained900_counter_v2_runtime4_actual/curves.svg'
        if curves.exists():
            cards[2]['evidence'].append(link(curves))
        cards[2]['provisional_calibrated_baseline'] = calibrated
        cards[2]['dependency'] = ('Separate calibrated G8 cohort completed six cycles and four verified effective updates. '
            '900-second byte and energy measurements are retained. Core-matrix MFU is an estimate; '
            'minute MFU is cycle interpolation, so sustained useful-MFU milestones and convergence remain unqualified. '
            'All 35 decoder layers reside on GPU0; generation occupies 35% of the measured window.')
        activities.append(dict(label='Small calibrated G8: 900-second measurement with verified learner updates; placement imbalance and learner time dominate the next optimization decision',
            at=calibrated['window_UTC'], status='measured', href=link(calibrated_path)))
    for name, label in [
        ('baseline32k-TP4-packed-LoRA-distributed-operation-closed-readout-v3.json', 'Four-GPU packed LoRA forward and manual gradients passed through direct P2P; full model and optimizer remain unqualified'),
        ('baseline32k-TP4-real-projection-operation-closed-readout-v2.json', 'Actual model-sized sharded projections passed forward and gradient checks; full-length native controls exceeded their allocation cap, so no full-length speedup ratio is claimed'),
        ('baseline32k-native-tail-trim-attention-closed-readout-v2.json', 'Removing masked trailing padding passed native attention forward and gradient checks on both architectures; full learner fit is next'),
    ]:
        evidence = RESEARCH/name
        if result := read(evidence):
            cards[3]['evidence'].append(link(evidence))
            activities.append(dict(label=label, at=(result.get('queue') or result.get('queue_receipt'))['finished_utc'], status='validated', href=link(evidence)))
    joint_path = RESEARCH/'baseline32k-large-joint-first-prefill-closed-readout-v1.json'
    if read(joint_path):
        cards[3]['evidence'].append(link(joint_path))
        cards[3]['dependency'] = ('Five local attention layers returned, then the first global attention layer ran out of memory. '
            'Direct grouped attention and removal of masked learner padding are being tested independently. '
            'No qualified complete-cycle result yet.')
    long_path = RESEARCH/'baseline32k-D512-online-GQA-prefill-long-shape-closed-readout-v1.json'
    if result := read(long_path):
        cards[3]['evidence'].append(link(long_path))
        activities.append(dict(label='Full-length grouped attention forward passed on RTX 5090; synthetic-mask capacity and selected-row agreement only, model and backward unqualified',
            at=result['queue_finished_UTC'], status='validated', href=link(long_path)))
    learner_path = RESEARCH/'baseline32k-large-B1-tail-trim-learner-closed-readout-v1.json'
    if result := read(learner_path):
        cards[3]['evidence'].append(link(learner_path))
        cards[3]['dependency'] = ('Removing nine masked trailing tokens allowed native full-length B1 loss and backward to finish with finite nonzero gradients. '
            'This diagnostic performed no optimizer update. The original-sampled G8 pilot is the next complete-cycle gate. '
            'No qualified complete-cycle result yet.')
        activities.append(dict(label='Large native learner: masked-tail trim passed full-length loss/backward capacity; no optimizer or complete-cycle qualification',
            at=result['queue']['finished_UTC'], status='validated', href=link(learner_path)))
    for version in (1,2):
        install_path = RESEARCH/f'baseline32k-unsloth-large-package-install-v{version}.json'
        install = read(install_path)
        if install:
            activities.append(dict(label=f'Unsloth TF5.8 environment: dependency installation {version}; GPU readiness unknown',
                at=install.get('finished_UTC'),status='completed' if install['passed'] else 'failed',
                href=link(install_path)))
    for size in ('small', 'large'):
        cards.append(dict(id=f'{size}_vllm', name=f'{size.title()} vLLM inference',
            status='Awaiting continuous prefill and decode measurement',
            average_mfu_pct=None, average_memory_pct=None, average_power_watts=None,
            productive_seconds=None, numerical=False, pilot=False, broader=False,
            sustained_mfu={str(target): sustained_mfu_status(None, target) for target in (10, 15, 20, 25)},
            charts=dict(mfu=[], bandwidth=[], power=[]), evidence=[],
            dependency='Bind useful prefill, decode, head and attention FLOPs to actual scheduler work, then measure the complete workload for 600 seconds and ten one-minute windows. Component profiles do not qualify a sustained baseline.'))
    small_candidate_path = RESEARCH/'baseline32k-small-sft-hybrid-cache16-closed-readout-v1.json'
    if candidate := small_sft_candidate_card(read(small_candidate_path), link(small_candidate_path)):
        cards[0].update(candidate)
        cards[0]['evidence'].append(link(small_candidate_path))
    panels = [cards[index] for index in (0, 1, 4, 5, 2, 3)]
    milestones = [dict(target_pct=target, mfu_consistency_met=all(
        card['sustained_mfu'][str(target)]['status'] == 'mfu_met' for card in panels),
        per_recipe={card['id']: card['sustained_mfu'][str(target)] for card in panels})
        for target in (10, 15, 20, 25)]
    return dict(schema='six_recipe32k_baseline_graphs_v1',refreshed_utc=datetime.now(timezone.utc).isoformat(),
        context_cap=32768,required_productive_seconds=600,required_minute_windows=10,
        panels=panels,activity=activities,milestones=milestones,
        local_scheduling=dict(observed_utc=queue.get('utc'),running=queue.get('running',[]),prepared=queue.get('pending',[]),idle_reason=queue.get('idle_reason'),availability=queue.get('availability'),scope='Availability is from owners and leases; low GPU activity does not release a leased card.'),
        reference_scope='Useful FLOPs / elapsed time / nominal dense BF16 peak of allocated cards. GPU busy is separate. DRAM uses per-card nominal memory bandwidth; PCIe uses Gen4 x16 endpoint encoding capacity, not a proven cable ceiling.',
        limits=['Baseline measurement is separate from numerical, pilot and broader-quality qualification.',
                'MFU consistency requires the full 600-second interval and each of ten 60-second windows. It does not establish numerical or quality qualification, or coverage of power, bandwidth and P2P measurements.',
                'Averages from incompatible workloads/allocations are not combined.',
                'No speedup or time-to-equivalent-quality claim; flat or missing data does not prove a hardware limit.'])


HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Six recipe 32K baselines</title>
<style>body{font:15px system-ui;margin:32px auto;max-width:1180px;padding:0 20px;color:#222;background:#fafafa}h1{font-size:25px;margin-bottom:8px}p{color:#666;line-height:1.5}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}article{background:white;border:1px solid #ddd;border-radius:10px;padding:20px}h2{font-size:20px;margin:0 0 8px}.status{color:#777;font-size:13px}.metrics{display:flex;justify-content:space-between;margin:20px 0;font-size:13px}.metrics b{display:block;font-size:23px;color:#222}svg{width:100%;height:150px}.plot{margin:16px 0}.label{font-size:13px;color:#555}.unknown{color:#999;padding:34px 0;text-align:center;border-bottom:1px solid #eee}a{color:#3565b6}details{font-size:13px;color:#666;margin-top:18px}li{margin:6px 0}footer{font-size:12px;color:#777;margin:20px 0}table{width:100%;border-collapse:collapse;font-size:13px;margin-top:24px}td,th{text-align:left;padding:12px;border-bottom:1px solid #ddd}#tip{position:fixed;background:#222;color:white;border-radius:6px;padding:10px;font-size:12px;pointer-events:none;display:none;max-width:330px;z-index:5}@media(max-width:750px){.grid{grid-template-columns:1fr}}</style>
<h1>Six recipe 32K baselines</h1><p>Ten-minute workload measurements. MFU consistency requires the whole run and every one-minute window. Hover over a point for detail; click for evidence.</p><div id="refresh"></div><div class="grid" id="panels"></div><table id="summary"></table><details><summary>Experiments and measurement scope</summary><p id="scope"></p><ul id="activity"></ul></details><footer>Measured results can still have quality checks pending. Empty graphs mean missing evidence, not zero utilization or a hardware limit. <a href="baseline_32k.json">Machine-readable data</a></footer><div id="tip"></div>
<script>
const D=__DATA__, ns='http://www.w3.org/2000/svg';
const all=D.panels.flatMap(p=>Object.values(p.charts).flat()),ts=all.map(p=>Date.parse(p.at)),lo=ts.length?Math.min(...ts):Date.now()-600000,hi=ts.length?Math.max(...ts):Date.now();
const fmt=t=>new Intl.DateTimeFormat('en-IN',{timeZone:'Asia/Kolkata',day:'2-digit',month:'short',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false}).format(new Date(t));
const val=(x,s='%')=>x==null?'Unknown':x.toFixed(2)+s;
const mfuVal=p=>p.average_mfu_range?p.average_mfu_range.map(x=>x.toFixed(2)).join('–')+'%':val(p.average_mfu_pct);
const powerVal=p=>p.average_power_range?p.average_power_range.map(x=>x.toFixed(2)).join('–')+' W':val(p.average_power_watts,' W');
document.querySelector('#refresh').textContent='Refreshed '+new Intl.DateTimeFormat('en-IN',{timeZone:'Asia/Kolkata',dateStyle:'medium',timeStyle:'medium'}).format(new Date(D.refreshed_utc))+' IST';
function element(tag,attrs={},parent){let e=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(attrs))e.setAttribute(k,v);if(parent)parent.append(e);return e}
function chart(box,points,kind,powerReference=3150){
let svg=element('svg',{viewBox:'0 0 500 150',role:'img','aria-label':kind+' over actual IST time'});box.append(svg);let top=kind==='power'?Math.max(powerReference,...points.map(p=>p.upper??p.value??0)):100;
let x=t=>42+438*(Date.parse(t)-lo)/Math.max(1,hi-lo),y=v=>115-100*v/top;
for(let v of [0,top/2,top]){element('line',{x1:42,x2:480,y1:y(v),y2:y(v),stroke:'#eee'},svg);let text=element('text',{x:35,y:y(v)+4,'text-anchor':'end',fill:'#888','font-size':10},svg);text.textContent=Math.round(v)+(kind==='power'?'W':'%')}
for(let[t,anchor]of [[lo,'start'],[(lo+hi)/2,'middle'],[hi,'end']]){let text=element('text',{x:42+438*(t-lo)/Math.max(1,hi-lo),y:139,'text-anchor':anchor,fill:'#888','font-size':10},svg);text.textContent=fmt(t)}
if(!points.length){let text=element('text',{x:260,y:68,'text-anchor':'middle',fill:'#999','font-size':12},svg);text.textContent='No measured '+(kind==='mfu'?'workload MFU':kind==='bandwidth'?'byte bandwidth':'board power')+' yet';return}
if(kind==='mfu'){element('line',{x1:42,x2:480,y1:y(25),y2:y(25),stroke:'#bbb','stroke-dasharray':'4 4'},svg);let text=element('text',{x:475,y:y(25)-4,'text-anchor':'end',fill:'#999','font-size':9},svg);text.textContent='25% target'}
for(const p of points){if(p.value!=null||p.lower==null||p.upper==null)continue;let color=kind==='mfu'?'#3775ca':kind==='power'?'#db9843':p.series.startsWith('Memory')?'#329b75':p.series.startsWith('PCIe read')?'#9b65ba':'#c27099';let a=element('a',{href:p.href,target:'_blank'},svg),l=element('line',{x1:x(p.at),x2:x(p.at),y1:y(p.lower),y2:y(p.upper),stroke:color,'stroke-width':5,'data-measurement':'range'},a),title=element('title',{},l);title.textContent=p.series+' · '+val(p.lower,kind==='power'?' W':'%')+' to '+val(p.upper,kind==='power'?' W':'%')+' · '+fmt(Date.parse(p.at))+' IST · '+p.note;}
let series={};for(const p of points)(series[p.series]??=[]).push(p);
for(const[name,ps]of Object.entries(series)){let color=kind==='mfu'?'#3775ca':kind==='power'?'#db9843':name.startsWith('Memory')?'#329b75':name.startsWith('PCIe read')?'#9b65ba':'#c27099';
let segment=[];function draw(){if(segment.length)element('polyline',{points:segment.map(p=>x(p.at)+','+y(p.value)).join(' '),fill:'none',stroke:color,'stroke-width':1.4,opacity:kind==='bandwidth'?.5:1},svg);segment=[]}for(const p of ps){if(p.value==null){draw();continue}segment.push(p)}draw();
for(const p of ps){if(p.value==null)continue;let a=element('a',{href:p.href,target:'_blank'},svg),c=element('circle',{cx:x(p.at),cy:y(p.value),r:kind==='power'?1.5:3,fill:color},a);c.addEventListener('pointerenter',event=>{let t=document.querySelector('#tip');t.textContent=name+' · '+val(p.value,kind==='power'?' W':'%')+' · '+fmt(Date.parse(p.at))+' IST · '+p.note;t.style.display='block';t.style.left=Math.min(event.clientX+12,innerWidth-350)+'px';t.style.top=event.clientY+12+'px'});c.addEventListener('pointerleave',()=>document.querySelector('#tip').style.display='none')}}}
for(const p of D.panels){let article=document.createElement('article');article.dataset.recipe=p.id;let h=document.createElement('h2');h.textContent=p.name;article.append(h);let st=document.createElement('div');st.className='status';st.textContent=p.status;article.append(st);let m=document.createElement('div');m.className='metrics';m.innerHTML='<span><b>'+mfuVal(p)+'</b>Useful MFU</span><span><b>'+val(p.average_memory_pct)+'</b>Memory'+(p.memory_average_kind?' · lower bound':'')+'</span><span><b>'+powerVal(p)+'</b>Board power</span>';article.append(m);
for(const[key,label]of [['mfu','Useful MFU · nominal BF16 reference = 100%'],['bandwidth','Bandwidth · memory / PCIe read / PCIe write'],['power','Power · '+(p.power_scope||'all allocated GPU boards')]]){let box=document.createElement('div');box.className='plot';let l=document.createElement('div');l.className='label';l.textContent=label;box.append(l);chart(box,p.charts[key],key,p.power_reference_watts);article.append(box)}
let detail=document.createElement('details'),summary=document.createElement('summary');summary.textContent=p.summary_scope||(p.productive_seconds?Math.round(p.productive_seconds)+' seconds · '+p.updates+' real updates · scope & evidence':'Dependency & evidence');detail.append(summary);let note=document.createElement('p');note.textContent=(p.dependency||p.cohort||p.scope)+' · Current: '+(p.current_experiment||'None dispatched')+' · Next: '+(p.next_prepared_experiment||'No admitted job')+(p.productive_seconds?(p.input_tokens_per_second==null?'':' · '+Math.round(p.input_tokens_per_second)+' input tokens/s')+' · '+p.board_energy_scope:'');detail.append(note);for(const href of p.evidence){let a=document.createElement('a');a.href=href;a.target='_blank';a.textContent='Evidence';detail.append(a,document.createTextNode(' · '))}article.append(detail);document.querySelector('#panels').append(article)}
const consistency=s=>s==='below_target'?'Below target':s==='mfu_met'?'MFU met · other checks separate':'Unproven';
document.querySelector('#summary').innerHTML='<tr><th>Recipe</th><th>Productive interval</th><th>MFU average</th><th>Memory average</th><th>Power average</th>'+D.milestones.map(m=>'<th>'+m.target_pct+'% consistency</th>').join('')+'</tr>'+D.panels.map(p=>'<tr><td>'+p.name+'</td><td>'+(p.productive_seconds?Math.round(p.productive_seconds)+'s':'Unknown')+'</td><td>'+mfuVal(p)+'</td><td>'+val(p.average_memory_pct)+(p.memory_average_kind?' ≥':'')+'</td><td>'+powerVal(p)+'</td>'+D.milestones.map(m=>'<td>'+consistency(p.sustained_mfu[String(m.target_pct)].status)+'</td>').join('')+'</tr>').join('');
document.querySelector('#scope').textContent=D.reference_scope;for(const e of D.activity){let li=document.createElement('li'),a=document.createElement('a');a.href=e.href;a.textContent=(e.at?fmt(Date.parse(e.at))+' IST · ':'')+e.status+' · '+e.label;li.append(a);document.querySelector('#activity').append(li)}
</script></html>'''


if __name__ == '__main__':
    data = build()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS/'baseline_32k.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    (RESULTS/'baseline_32k.html').write_text(HTML.replace('__DATA__',json.dumps(data,allow_nan=False).replace('</',r'<\/')))
    print(json.dumps(dict(url='http://127.0.0.1:8878/benchmarks/results/training_perf/baseline_32k.html',panels=len(data['panels']),refreshed_utc=data['refreshed_utc'])))
