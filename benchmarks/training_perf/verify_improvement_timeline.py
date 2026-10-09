"""Independently check retained evidence and the offline four-recipe timeline.

No training, CUDA, queue mutation, or notification calls. Browser checks run in
an isolated Chrome process with its GPU disabled, on the caller's CPU affinity.
"""
import argparse
from datetime import datetime, timedelta, timezone
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from urllib.parse import unquote, urlparse


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "benchmarks/results/training_perf"
RESEARCH = ROOT / "benchmarks/training_perf/research"
EXPECTED = {"small_sft", "large_sft", "small_grpo", "large_grpo"}


def read(path):
    return json.loads(Path(path).read_text())


def when(value):
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    assert result.tzinfo, f"Timestamp lacks timezone: {value}"
    return result.astimezone(timezone.utc)


def close(actual, expected, context):
    assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9), (
        context, actual, expected
    )


def evidence_check(link):
    path = Path(link["path"])
    assert path.is_absolute() and path.is_file(), f"Missing evidence: {path}"
    assert (OUTPUT / unquote(link["href"])).resolve() == path.resolve(), (
        "Evidence URL points to different file", link
    )
    # Immutable evidence is checked against exact bytes; live state may be
    # refreshed after a dashboard snapshot and is reported separately.
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": str(path), "snapshot_sha256": link.get("sha256"),
            "current_sha256": digest, "snapshot_still_current": digest == link.get("sha256")}


def source_points(data, filename):
    return [event for panel in data["panels"] for event in panel["events"]
            if event.get("source_readout", "").endswith(filename)]


def verify_atomic_loader_pair_fixtures():
    """Small retained metadata fixtures; no collect(), history or tensor sweep."""
    spec=importlib.util.spec_from_file_location('atomic_timeline_under_test',ROOT/'benchmarks/training_perf/improvement_timeline.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    native=OUTPUT/'gpu_queue/jobs/sft31_six_varying_quality_cached_v1_r6'
    launch,receipt,result=[read(native/name) for name in ('launch.json','receipt.json','worker/result.json')]
    cpu=read(OUTPUT/'gpu_queue/jobs/e2b_current_attention_VJP_joined_independent_CPU_resume_20261009_v1/receipt.json')
    directory=module.QUEUE/'sft31_row_only_cached6_matched_pair_resume_20261009_v1'
    start,finish=when(launch['started_utc']),when(receipt['finished_utc']);middle=start+(finish-start)/2
    intervals={'candidate':(start+timedelta(seconds=1),middle-timedelta(seconds=1)),
               'control':(middle+timedelta(seconds=1),finish-timedelta(seconds=1))}
    data=dict(schema='sft31_loader_only_matched_original_cached6_readout_v1',operation={'job':str(directory)},
              performance_qualified=False,quality_qualified=True,arms={},performance={},whole_child_wall_seconds={},
              actual_whole_queue_wall={},complete_child_board_energy={},checkpoint_conditioning={},evidence_SHA256={},
              outer_pair_wall_seconds=receipt['wall_seconds'],outer_pair_receipt=receipt,concurrent_host_work={'fixture':True})
    class FixtureMetadata:
        def __init__(self):self.values={};self.warnings=[]
        def load(self,path):return self.values.get(str(path))
        def evidence(self,path):
            value=self.load(path)
            return {'path':str(path),'href':'fixture-only/'+Path(path).name,'sha256':hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()} if value else None
    meta=FixtureMetadata()
    for arm,(a,b) in intervals.items():
        seconds=(b-a).total_seconds();board={'joules':result['measured_loop']['joules'],'scope':'Synthetic storage-layout fixture only'}
        warm={'wall_seconds':1,'scope':'Synthetic storage-layout fixture only'}
        value={'mode':arm,'started_utc':a.isoformat(),'finished_utc':b.isoformat(),'whole_child_wall_seconds':seconds,
               'exit_code':0,'complete_child_board_energy':board,'checkpoint_conditioning':warm}
        path=directory/'worker'/arm/'receipt.json';meta.values[str(path)]=value
        data['arms'][arm]={'job':str(directory),'worker':str(path.parent),'receipt':value}
        data['performance'][arm]=result['measured_loop'];data['whole_child_wall_seconds'][arm]=seconds;data['actual_whole_queue_wall'][arm]=seconds
        data['complete_child_board_energy'][arm]=board;data['checkpoint_conditioning'][arm]=warm;data['evidence_SHA256'][str(path)]=meta.evidence(path)['sha256']
    jobs={directory.name:dict(status='completed',start_utc=start.isoformat(),finish_utc=finish.isoformat(),gpus=list(range(6)))}
    points={arm:module.loader_pair_arm(data,arm,meta,jobs,cpu['finished_utc']) for arm in ('control','candidate')}
    assert all(points.values()),meta.warnings
    assert points['candidate']['at']!=points['control']['at']
    for arm,row in points.items():
        assert row['at']==intervals[arm][0].isoformat() and row['finish']==intervals[arm][1].isoformat()
        assert row['qualification_utc']==when(cpu['finished_utc']).isoformat()
        assert row['performance_eligible'] is False and row['metrics']['job_seconds']==data['whole_child_wall_seconds'][arm]
        assert row['metric_sources']['job_seconds']==f'arms.{arm}.receipt.whole_child_wall_seconds'
        assert row['metrics']['whole_child_gpu_joules']==data['complete_child_board_energy'][arm]['joules']
        assert row['metric_units']['job_seconds']=='whole child seconds'
    rejected=[]
    cases=(('unknown_schema',lambda d:d.update(schema='unknown')),
           ('mismatched_job',lambda d:d['operation'].update(job=str(native))),
           ('source_SHA_mismatch',lambda d:d['evidence_SHA256'].update({str(directory/'worker/control/receipt.json'):'f'*64})),
           ('timezone_missing',lambda d:d['arms']['control']['receipt'].update(started_utc='2026-10-09T01:00:00')),
           ('outside_outer_clock',lambda d:d['arms']['control']['receipt'].update(finished_utc=(finish+timedelta(seconds=1)).isoformat())),
           ('eight_updates',lambda d:d['performance']['control'].update(updates=8)),
           ('scope_mismatch',lambda d:d['whole_child_wall_seconds'].update(control=1)))
    for name,change in cases:
        changed=copy.deepcopy(data);change(changed)
        local=FixtureMetadata();local.values={str(directory/'worker'/arm/'receipt.json'):changed['arms'][arm]['receipt'] for arm in ('control','candidate')}
        if name in ('timezone_missing','outside_outer_clock'):
            changed['evidence_SHA256'][str(directory/'worker/control/receipt.json')]=local.evidence(directory/'worker/control/receipt.json')['sha256']
        assert module.loader_pair_arm(changed,'control',local,jobs,cpu['finished_utc']) is None,name
        rejected.append(name)
    assert module.loader_pair_arm(data,'control',meta,jobs,None)['qualification_utc'] is None
    template=(ROOT/'benchmarks/training_perf/improvement_timeline.html').read_text()
    function=template.split('function qualified(e,tier){',1)[1].split('}',1)[0]
    program='function qualified(e,tier){'+function+'}\n'+'''const e={qualification:{pilot:true,numerical:false,broader:false},status:'provisional',performance_eligible:false};
if(qualified(e,'pilot'))throw Error('Provisional performance entered qualified best');
const rows=[e];if(rows.filter(x=>qualified(x,'pilot')).length)throw Error('Qualified summary admitted provisional');
delete e.performance_eligible;if(!qualified(e,'pilot'))throw Error('Legacy pilot behavior changed');
e.status='rejected';if(qualified(e,'pilot'))throw Error('Rejected legacy point admitted');console.log('pass');'''
    call=subprocess.run(['/usr/bin/node','--jitless','--max-old-space-size=32','--no-expose-wasm','-e',program],capture_output=True,text=True,timeout=10)
    assert call.returncode==0 and call.stdout.strip()=='pass',(call.stdout,call.stderr)
    return {'status':'pass','scope':'Synthetic atomic storage layout derived from actual retained cached6 JSON and actual CPU receipt; never used as dashboard measurements.',
            'real_metadata_fixture':str(native),'CPU_clock_fixture':str(OUTPUT/'gpu_queue/jobs/e2b_current_attention_VJP_joined_independent_CPU_resume_20261009_v1/receipt.json'),
            'negative_rejections':rejected,'checks':['Different actual-arm clock fields retain unequal positions','Actual CPU receipt supplies quality decision clock',
                'Whole child and measured-loop board energy retain separate scopes','Missing CPU clock stays unknown','Pilot true/performance false is excluded from qualified curve and summary by actual JS predicate',
                'Legacy predicate behavior preserved','Unknown schema/job/SHA/clock/schedule/scope never falls back to outer clock'],
            'dashboard_build_calls':0,'browser_calls':0,'tensor_or_model_reads':0,'training_or_CUDA_calls':0}


def verify_data(data):
    assert data["timezone"] == "Asia/Kolkata"
    assert {panel["id"] for panel in data["panels"]} == EXPECTED
    assert len(data["panels"]) == 4
    assert data.get("hardware_limit_reached") is False
    close(when(data["generated_IST"]).timestamp(), when(data["generated_utc"]).timestamp(), "Refresh time")
    assert data["refresh"]["notifications"] is False
    checked = {}
    all_events = [event for panel in data["panels"] for event in panel["events"]]
    assert all_events
    for panel in data["panels"]:
        assert panel.get("current") and panel.get("next") and panel.get("blocking"), panel["id"]
        for event in panel["events"]:
            stamp = when(event["at_utc"])
            close(when(event["at_IST"]).timestamp(), stamp.timestamp(), event["id"])
            assert event.get("evidence"), f"Point without evidence: {event['id']}"
            for link in event["evidence"]:
                if link["path"] not in checked:
                    checked[link["path"]] = evidence_check(link)
            qualifications = event["qualification"]
            assert set(qualifications) >= {"numerical", "pilot", "broader"}
            if any(qualifications.values()) and event.get("qualification_utc"):
                verified = when(event["qualification_utc"])
                assert verified >= stamp, f"Qualification predates represented measurement: {event['id']}"
            if panel["id"].endswith("grpo") and event.get("scope") == "complete cycle" and any(qualifications.values()):
                assert event.get("genuine_learner_updates", 0) > 0
                assert event.get("complete_cycle_measured") is True
            if event.get("cohort_id"):
                assert event.get("cohort_label") and event.get("primary_metric")
    immutable_changed = [item for item in checked.values() if not item["snapshot_still_current"]
                         and Path(item["path"]).name not in ("optimization-stage-status.json", "status.json")]
    assert not immutable_changed, f"Immutable evidence changed after dashboard snapshot: {immutable_changed[:3]}"
    activities = data["activities"]
    assert activities and any(item["status"] == "failed" for item in activities)
    for item in activities:
        when(item["start_utc"])
        if item.get("finish_utc"):
            assert when(item["finish_utc"]) >= when(item["start_utc"])

    # Compare actual measurements and qualification against authoritative
    # readouts rather than recalculate values using the dashboard builder.
    av_name = "e2b-sft-av-cache48-readout-resume-20261008-result-v2.json"
    av = read(RESEARCH / av_name)
    points = source_points(data, av_name)
    assert len(points) >= 2, "AV48 matched measurements missing"
    for arm, values in av["performance"].items():
        if not isinstance(values, dict):
            continue
        event = next(item for item in points if item["label"].endswith(" · " + arm))
        close(event["metrics"]["input_tokens_per_second"], values["input_tokens_per_second"], "AV48 throughput")
        close(event["metrics"]["gpu_joules"], values["joules"], "AV48 loop board energy")
        assert event["qualification"]["pilot"] == av["quality_reuse"]["eligible"]
        assert event["qualification"]["broader"] is False
        expected_label = "e2b_sft_av_cache48_resume_20261008_" + ("av" if arm == "AV_cache" else arm) + "_v3_r48"
        assert event["run_labels"] == [expected_label], "Ambiguous AV arm binding"
        job = OUTPUT / "gpu_queue/jobs" / expected_label
        assert when(event["at_utc"]) == when(read(job / "launch.json")["started_utc"])
        assert when(event["qualification_utc"]) >= when(read(job / "receipt.json")["finished_utc"])
        close(event["metrics"]["useful_mfu_pct"], values["estimated_mfu_pct_of_nominal_dense_bf16"], "AV48 useful MFU")

    endpoint_name = "sft31-time-to-equivalent-quality-resume-20261008-readout-result-v1.json"
    endpoint = read(RESEARCH / endpoint_name)
    points = source_points(data, endpoint_name)
    assert len(points) >= 2
    for arm, values in endpoint["actual_training_loop"].items():
        event = next(item for item in points if item["label"].endswith(" · " + arm))
        close(event["metrics"]["input_tokens_per_second"], values["input_tokens_per_second"], "Large endpoint loop throughput")
        close(event["metrics"]["job_seconds"], endpoint["actual_whole_queue_wall"][arm], "Large endpoint whole job")
        assert event["updates"] == values["updates"]
        assert event["qualification"]["pilot"] and not event["qualification"]["broader"]
        assert "6 versus 8" in event["note"] or "6 vs 8" in event["note"], "Endpoint workload mix must be explicit"
        close(event["metrics"]["useful_mfu_pct"], values["estimated_mfu_pct_of_nominal_dense_bf16"], "Large endpoint useful MFU")
    assert endpoint["actual_whole_queue_wall"]["retain"] > endpoint["actual_whole_queue_wall"]["control"]

    hot_name = "sft31-native-packed-backward-resume-20261008-host-layout-six-update-readout-result-v1.json"
    hot = read(RESEARCH / hot_name)
    hot_points = source_points(data, hot_name)
    assert len(hot_points) >= 2, "Separate local hot7 six-update cohort missing"
    for arm, values in hot["arms"].items():
        event = next(item for item in hot_points if item["label"].endswith(" · " + arm))
        close(event["metrics"]["input_tokens_per_second"], values["result"]["measured_loop"]["input_tokens_per_second"], "Hot7 throughput")
        assert event["qualification"]["pilot"] == hot["quality_qualified"]
    assert set(item["cohort_id"] for item in hot_points).isdisjoint(item["cohort_id"] for item in points), "Incompatible hot7 / selected6-mapped8 cohorts merged"

    rejection = OUTPUT / "gpu_queue/jobs/e2b_current_attention_VJP_joined_independent_CPU_resume_20261009_v1/worker/current-full-VJP-independent-result.json"
    if rejection.exists():
        source = read(rejection)
        assert source["qualified"] is False and source["numerical_qualification"] is False
        assert source["GPU_receipt"]["exit_code"] == 0
        retained = [event for event in all_events if any(link["path"] == str(rejection) for link in event["evidence"])]
        assert retained and any(event["status"] == "rejected" for event in retained), "C0 full-attention numerical gate failure missing from rejected candidates"
        assert all(not any(event["qualification"].values()) for event in retained)

    case1_path = RESEARCH / "sft31-current-case1-FP64-gQ-independent-readout-resume-20261009-result-v2.json"
    case1_checks = []
    if case1_path.exists():
        case1 = read(case1_path)
        assert case1["actual_operation_receipt_exit_code"] == 0
        assert case1["both_gQ_strict_accuracy_qualified"] is False
        assert case1["performance_qualified"] is False and case1["promotion"] is False
        heads = {row["head"]: row["independent_metrics"] for row in case1["head_reports"]}
        assert set(heads) == {20, 21, 22, 23}
        for head, metrics in heads.items():
            for arm in ("control", "candidate"):
                assert metrics[arm]["row_violations"] == 0
                assert metrics[arm]["coordinate_violations"] == (1 if head == 23 else 0)
        operation_receipt = read(Path(case1["actual_operation_job"]) / "receipt.json")
        assert operation_receipt["exit_code"] == 0
        assert when(operation_receipt["finished_utc"]) == when(case1["operation_finished_utc"])
        assert when(case1["finished_utc"]) >= when(operation_receipt["finished_utc"])
        retained = [event for event in all_events if any(link["path"] == str(case1_path) for link in event["evidence"])]
        assert retained and any(event["status"] == "rejected" for event in retained), "C0 case1 FP64 strict-gate rejection missing"
        assert all(not any(event["qualification"].values()) for event in retained)
        assert any(when(event["at_utc"]) == when(case1["finished_utc"]) for event in retained), "Case1 rejection must use actual earned independent readout timestamp"
        assert any(any(link["path"] == str(Path(case1["actual_operation_job"]) / "receipt.json") for link in event["evidence"]) for event in retained), "Case1 rejection lacks actual GPU receipt link"
        case1_checks = ["Case1 GPU C0 remains distinct from strict numerical rejection",
                        "Both head23 one-coordinate failures and zero row failures preserved",
                        "Case1 rejection uses actual independent readout timestamp and GPU receipt"]

    startup_path = OUTPUT / "gpu_queue/jobs/sft31_row_only_full_init_resume_20261009_v1/worker/result.json"
    startup_checks = []
    if startup_path.exists():
        startup = read(startup_path)
        assert startup["forward_calls"] == 0
        assert startup["page_cache_or_repeatability_controlled"] is False
        assert startup["order"] == ["control", "candidate"]
        assert len(startup["comparisons"]) == 6
        assert all(row["all_state_and_aliases_exact"] for row in startup["comparisons"])
        retained = [event for event in all_events if any(link["path"] == str(startup_path) for link in event["evidence"]) and event.get("metrics")]
        assert len(retained) == 2, "Provisional startup component pair missing"
        expected = {"control": startup["max_control_init_seconds"], "candidate": startup["max_candidate_init_seconds"]}
        for arm, seconds in expected.items():
            event = next(event for event in retained if event.get("arm") == arm or event["label"].endswith(" · " + arm))
            assert event["status"] == "provisional" and not any(event["qualification"].values())
            assert not event.get("qualification_utc")
            close(event["metrics"][event["primary_metric"]], seconds, "Startup max-rank component time")
            assert "startup" in event["scope"].lower() or "initialization" in event["scope"].lower()
            assert "job_seconds" not in event["metrics"], "Startup component cannot stand in for whole-job timing"
            assert event["cohort_id"] not in {point["cohort_id"] for point in source_points(data, endpoint_name)}, "Startup and equivalent-quality job cohort merged"
        startup_checks = ["Row-only startup times match retained 311.678s / 34.280s maximum-rank measurements",
                          "All six initial states exact but zero forwards; single order/cache uncontrolled",
                          "Startup remains a provisional component, separate from whole job and quality"]

    train27_checks = []
    prepared_train27 = RESEARCH / "e2b-next-TRAIN27-resume-20261009-preparation-v3.json"
    if prepared_train27.exists():
        preparation = read(prepared_train27)
        selected = preparation["selected_task"]
        task_ids = read(ROOT / "benchmarks/task_ids.json")
        assert selected["task_number"] == 27
        assert task_ids[selected["task_number"] - 1] == selected["instance_id"] == "fastapi_14306"
        assert preparation["optimizer_or_fullcycle_or_quality_admitted"] is False
        prior = read(RESEARCH / "e2b-next-TRAIN27-resume-20261009-preparation-v2.json")
        assert prior["selected_task"]["task_number"] == 25, "Retain rejected old task metadata as evidence"
        train27_checks = ["Prepared TRAIN27 task index matches canonical #27 fastapi_14306",
                          "Rejected old task-number25 preparation retained; no optimizer or cycle qualification inferred"]

    return {"point_count": len(all_events), "activity_count": len(activities),
            "point_evidence_files_verified": len(checked), "evidence": list(checked.values()),
            "earned_qualification_with_unknown_clock": [event["id"] for event in all_events
                 if any(event["qualification"].values()) and not event.get("qualification_utc")],
            "checks": ["Four recipes; timezone-aware actual timestamps", "Every point links existing exact metadata evidence",
                       "Qualified timestamps follow measurements", "Independent AV48 metric and qualification checks",
                       "Large mapped8 whole-job regression retained separately from loop gain",
                       "Separate hot7 local pilot and selected6/mapped8 endpoint cohorts",
                       "Failed experiments retained", "No unsupported hardware-limit or GRPO learner qualification", *case1_checks, *startup_checks, *train27_checks]}


def verify_details_browser(data, rss_limit_bytes):
    # The app does not expose a browser/Node REPL tool in this session. Reuse
    # the repository's isolated Playwright verification route.
    from playwright.sync_api import sync_playwright

    errors = []
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True,
                                          args=["--disable-gpu", "--disable-dev-shm-usage", "--disable-extensions",
                                                "--renderer-process-limit=1", "--disable-features=BackForwardCache",
                                                "--js-flags=--max-old-space-size=96"])
        page = browser.new_page(viewport={"width": 1560, "height": 1100}, device_scale_factor=1)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((OUTPUT / "improvement_timeline_details.html").as_uri(), wait_until="load")
        page.wait_for_function("document.querySelectorAll('.panel .chart[data-xmin]').length === 4")
        body = page.locator("body").inner_text()
        assert body.lower().count("no qualified complete-cycle result yet") >= 2
        assert "IST" in body and ("Snapshot" in body or "Latest" in body)
        assert page.locator(".panel[data-recipe]").count() == 4
        assert set(page.locator(".panel").evaluate_all("ps=>ps.map(p=>p.dataset.recipe)")) == EXPECTED
        assert page.locator("#recipe-summary tbody tr").count() == 4, "Four-recipe summary table missing"
        assert page.locator('[data-role="known-dispatch-gap"]').count() == 2, "Retained dispatch-gap intervals not rendered"
        gap_context = page.locator("#gap-context").inner_text()
        assert "16.778521" in gap_context and "505.718202" in gap_context
        assert "not" in gap_context.lower() and "idle" in gap_context.lower(), "Gap availability limitation missing"
        bounds = page.locator(".chart,#activity").evaluate_all(
            "ss=>ss.map(s=>[Number(s.dataset.xmin),Number(s.dataset.xmax)])")
        assert len(bounds) == 5 and len(set(map(tuple, bounds))) == 1, bounds
        # Verify real spatial positions, not just claimed datetime labels.
        spatial = page.locator(".panel .chart").evaluate_all("""charts=>charts.flatMap(svg=>Array.from(svg.querySelectorAll('circle[data-event]')).map(c=>({recipe:svg.closest('.panel').dataset.recipe,id:c.dataset.event,x:Number(c.getAttribute('cx')),xmin:Number(svg.dataset.xmin),xmax:Number(svg.dataset.xmax)})))""")
        by_id = {event["id"]: event for panel in data["panels"] for event in panel["events"]}
        for marker in spatial:
            # JavaScript Date represents whole milliseconds, while receipts
            # retain microseconds. Compare the same represented timestamp.
            stamp = int(when(by_id[marker["id"]]["at_utc"]).timestamp() * 1000)
            expected_x = 76 + (stamp - marker["xmin"]) / (marker["xmax"] - marker["xmin"]) * 1100
            close(marker["x"], expected_x, "Unequal time gaps have proportional marker positions")
        assert len(spatial) >= 4, "Insufficient rendered evidence points"
        # Every displayed event retains clickable evidence, including failures.
        assert page.locator("#records tr").count() == len(by_id)
        evidence_urls = page.locator("#records a").evaluate_all("aa=>aa.map(a=>a.href)")
        assert evidence_urls and all(urlparse(value).scheme == "file" for value in evidence_urls)
        for value in set(evidence_urls):
            assert Path(unquote(urlparse(value).path)).is_file(), value
        for recipe in EXPECTED:
            panel = page.locator(f'.panel[data-recipe="{recipe}"]')
            assert panel.locator(".status-line").inner_text().strip()
            assert all(word in panel.locator(".summary").inner_text() for word in ("Baseline", "Qualified best", "Provisional best", "gain", "Completed"))
            if recipe.endswith("grpo"):
                assert panel.locator('[data-role="qualified-best"]').count() == 0, "Unsupported GRPO pilot line"
        # Actual controls, including a shared time-window change and all
        # qualification tiers, must update the rendered charts coherently.
        page.locator("#window").select_option("24")
        zoom_bounds = page.locator(".chart,#activity").evaluate_all(
            "ss=>ss.map(s=>[Number(s.dataset.xmin),Number(s.dataset.xmax)])")
        assert len(set(map(tuple, zoom_bounds))) == 1
        close(zoom_bounds[0][1] - zoom_bounds[0][0], 24 * 3600 * 1000, "Shared date-window zoom")
        page.locator("#zoom-in").click()
        narrowed = page.locator(".chart,#activity").evaluate_all(
            "ss=>ss.map(s=>[Number(s.dataset.xmin),Number(s.dataset.xmax)])")
        assert len(set(map(tuple, narrowed))) == 1
        close(narrowed[0][1] - narrowed[0][0], 12 * 3600 * 1000, "Shared zoom button")
        page.locator("#zoom-out").click()
        page.locator("#tier").select_option("broader")
        assert page.locator('[data-role="qualified-best"]').count() == 0, "Unsupported broader quality curve"
        page.locator("#tier").select_option("numerical")
        page.locator("#tier").select_option("pilot")
        page.locator("#window").select_option("all")
        # AV48 is the independently verified small-SFT reference. Select that
        # cohort before testing point interaction and evidence navigation.
        av_panel = page.locator('.panel[data-recipe="small_sft"]')
        av_option = av_panel.locator(".cohort option").filter(has_text="48-update AV-cache").first
        av_value = av_option.get_attribute("value")
        av_panel.locator(".cohort").select_option(av_value)
        av_panel.locator(".metric").select_option("input_tokens_per_second")
        assert av_panel.locator(".chart circle[data-event]").count() == 2
        assert av_panel.locator('[data-role="qualified-best"]').count() == 1
        path = av_panel.locator('[data-role="qualified-best"]').get_attribute("d")
        import re
        first_x = float(re.match(r"M\s*([0-9.eE+-]+)", path)[1])
        bounds = av_panel.locator(".chart").evaluate("s=>[Number(s.dataset.xmin),Number(s.dataset.xmax)]")
        av_rows = source_points(data, "e2b-sft-av-cache48-readout-resume-20261008-result-v2.json")
        qualification_ms = min(int(when(item["qualification_utc"]).timestamp() * 1000) for item in av_rows)
        expected_step_x = 76 + (qualification_ms - bounds[0]) / (bounds[1] - bounds[0]) * 1100
        close(first_x, expected_step_x, "Best step begins at actual qualification decision")
        summary = av_panel.locator(".summary").inner_text()
        assert "6.02%" in summary, summary
        point = av_panel.locator(".chart circle[data-event]").last
        point.scroll_into_view_if_needed()
        point.hover()
        page.locator("#tip").wait_for(state="visible")
        point.click()
        page.locator("#tip").wait_for(state="visible")
        assert page.locator("#tip a").count() > 0
        clicked_href = page.locator("#tip a").first.get_attribute("href")
        with page.expect_navigation(wait_until="load"):
            page.locator("#tip a").first.click()
        clicked_path = Path(unquote(urlparse(page.url).path))
        assert clicked_path.resolve() == (OUTPUT / unquote(clicked_href)).resolve()
        assert json.loads(clicked_path.read_text()), "Evidence click must reach readable actual metadata"
        page.go_back(wait_until="load")
        page.wait_for_function("document.querySelectorAll('.panel .chart[data-xmin]').length === 4")
        large_panel = page.locator('.panel[data-recipe="large_sft"]')
        endpoint_value = large_panel.locator(".cohort option").filter(has_text="equivalent-quality terminal").first.get_attribute("value")
        large_panel.locator(".cohort").select_option(endpoint_value)
        large_panel.locator(".metric").select_option("input_tokens_per_second")
        assert "not a matched-update speedup" in large_panel.locator(".scope").inner_text()
        assert large_panel.locator(".summary div").nth(3).locator("b").inner_text() == "unmeasured", "Different six/eight update mixes must not yield matched-throughput gain"
        large_panel.locator(".metric").select_option("job_seconds")
        assert large_panel.locator(".summary div").nth(3).locator("b").inner_text() == "0%", "Slower mapped8 endpoint must not become whole-job best"
        hot_value = large_panel.locator(".cohort option").filter(has_text="hot7 six-update").first.get_attribute("value")
        large_panel.locator(".cohort").select_option(hot_value)
        large_panel.locator(".metric").select_option("input_tokens_per_second")
        assert "92.65%" in large_panel.locator(".summary").inner_text()
        assert "qualification clock unrecorded" in large_panel.locator(".scope").inner_text()
        assert large_panel.locator('[data-role="qualified-best"]').count() == 0, "Undated hot7 qualification must not invent a dated step"
        startup_path = OUTPUT / "gpu_queue/jobs/sft31_row_only_full_init_resume_20261009_v1/worker/result.json"
        startup_events = [event for panel in data["panels"] for event in panel["events"]
                          if event.get("metrics") and any(link["path"] == str(startup_path) for link in event["evidence"])]
        if startup_events:
            large_panel.locator(".cohort").select_option(startup_events[0]["cohort_id"])
            large_panel.locator(".metric").select_option(startup_events[0]["primary_metric"])
            assert large_panel.locator(".chart circle[data-event]").count() == 2
            assert "311.68" in large_panel.locator(".summary").inner_text()
            assert "34.28" in large_panel.locator(".summary").inner_text()
            assert large_panel.locator(".summary div").nth(3).locator("b").inner_text() == "unmeasured"
            for tier in ("pilot", "numerical", "broader"):
                page.locator("#tier").select_option(tier)
                assert large_panel.locator('[data-role="qualified-best"]').count() == 0, "Startup cannot become a qualified training curve"
            page.locator("#tier").select_option("pilot")
        page.locator("#reset").click()
        page.locator("#search").fill("failed")
        assert page.locator("#records tr").count() > 0
        assert all("failed" in value.lower() for value in page.locator("#records tr").all_inner_texts())
        page.locator("#search").fill("")
        page.locator("#table-recipe").select_option("small_grpo")
        assert page.locator("#records tr").count() == len(next(p["events"] for p in data["panels"] if p["id"] == "small_grpo"))
        page.locator("#table-recipe").select_option("all")
        assert not errors, errors
        page.screenshot(path=str(OUTPUT / "improvement_timeline-details-preview.png"), full_page=True)
        page.set_viewport_size({"width": 720, "height": 1000})
        assert page.locator(".panel").count() == 4
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 2"), "Mobile horizontal overflow"
        page.screenshot(path=str(OUTPUT / "improvement_timeline-details-mobile-preview.png"), full_page=True)
        snapshot = page.evaluate("({title:document.title, svg:document.querySelectorAll('svg').length, panels:Array.from(document.querySelectorAll('.panel[data-recipe]')).map(p=>p.dataset.recipe)})")
        processes = subprocess.check_output(["ps", "-eo", "pid,ppid,rss"], text=True)
        descendants = {os.getpid()}
        records = [list(map(int, line.split())) for line in processes.splitlines()[1:]]
        while True:
            children = {pid for pid, parent, _ in records if parent in descendants}
            if children <= descendants:
                break
            descendants |= children
        sampled_rss = sum(rss * 1024 for pid, _, rss in records if pid in descendants)
        assert sampled_rss < rss_limit_bytes, f"Browser verifier exceeds assigned RSS budget: {sampled_rss} > {rss_limit_bytes}"
        browser.close()
    return {"browser": "Isolated headless Chrome with GPU disabled; app browser/Node tool unavailable",
            "page_errors": errors, "render_snapshot": snapshot,
            "process_tree_RSS_bytes_at_sample": sampled_rss,
            "process_tree_RSS_limit_bytes": rss_limit_bytes,
            "shared_axis_bounds_milliseconds": bounds, "spatial_point_positions_checked": len(spatial),
            "clicked_evidence_path": str(clicked_path), "candidate_and_failure_links_checked": len(set(evidence_urls)),
            "checks": ["Four panels and activity strip render on identical actual IST date bounds",
                       "Unequal datetime gaps have proportional SVG positions",
                       "Both GRPO panels state unknown complete-cycle result and draw no pilot line",
                       "Shared 24-hour date zoom, tier selectors, cohort and metric selectors work",
                       "AV48 comparable gain is 6.02%; selected qualification curve renders",
                       "Actual point hover/click and evidence navigation reach authoritative metadata",
                       "All candidate/failure table evidence URLs resolve", "Search and recipe filters work",
                       "Known scheduling gaps and admission/preparation context visible with availability limitations",
                       "Selected6/mapped8 different-workload gain unknown; slower job cannot become best",
                       "Separate hot7 92.65% local pilot with undated qualification and no fabricated step",
                       "Desktop and 720px responsive screenshots; no JavaScript errors"]}



def verify_simple_sources():
    """Syntax and small semantic fixtures only; never a browser-render claim."""
    template = ROOT / 'benchmarks/training_perf/simple_improvement_timeline.html'
    source = template.read_text()
    assert source.count('__DATA__') == 1
    assert 'improvement_timeline_details.html' in source
    assert '<script src=' not in source and '<link' not in source
    program = source.split('<script>', 1)[1].split('</script>', 1)[0]
    helpers = program.split('function pointTime(point){', 1)[1].split('function svgEl(', 1)[0]
    test = "function pointTime(point){" + helpers + r"""
const pilot={numerical:false,pilot:true,broader:false};
const point=(at,value,status='pilot-qualified',extra={})=>({at_utc:at,value,status,qualification:pilot,...extra});
const a='2026-10-09T00:00:00+00:00',b='2026-10-09T00:01:00+00:00',c='2026-10-09T00:03:00+00:00';
const overview={generated_utc:c,recipes:[{charts:{mfu:{points:[point(a,20),point(b,21),point(c,22)]}}}]};
const [lo,hi]=plotDomain(overview,'all');
const x=t=>(t-lo)/(hi-lo)*300,y=v=>100-v;
if(x(Date.parse(a))!==0||x(Date.parse(b))!==100||x(Date.parse(c))!==300)throw Error('Unequal gaps flattened');
if(hi-lo!==180000)throw Error('Wrong actual axis');
const [daylo,dayhi]=plotDomain(overview,'24');if(dayhi-daylo!==86400000)throw Error('Wrong shared window');
for(const p of [point(b,99,'provisional'),point(b,99,'rejected'),point(b,99,'failed'),point(b,99,'pilot-qualified',{performance_eligible:false}),point(b,99,'numerically-qualified',{qualification:{numerical:true,pilot:false,broader:false}}),point(null,99)])if(canDrawBest(p))throw Error('Unqualified or undated best admitted');
const curve=stepCommands([point(a,20),point(b,99,'rejected'),point(c,22)],x,y,lo,hi);
if(!curve.includes('H300 V78')||curve.includes('V1'))throw Error('Best path admits rejected point');
if(stepCommands([point(b,99,'provisional')],x,y,lo,hi)!=='')throw Error('Provisional line');
console.log('pass');
"""
    # Parse the entire real page script without executing DOM/fetch operations.
    syntax = subprocess.run(['/usr/bin/node', '--jitless', '--max-old-space-size=32',
                             '--no-expose-wasm', '-e', 'new Function(' + json.dumps(program.replace('__DATA__', '{}')) + ')'],
                            capture_output=True, text=True, timeout=10)
    assert syntax.returncode == 0, syntax.stderr
    call = subprocess.run(['/usr/bin/node', '--jitless', '--max-old-space-size=32',
                           '--no-expose-wasm', '-e', test], capture_output=True, text=True, timeout=10)
    assert call.returncode == 0 and call.stdout.strip() == 'pass', (call.stdout, call.stderr)
    return {'status': 'pass', 'template_sha256': hashlib.sha256(template.read_bytes()).hexdigest(),
            'checks': ['Actual page JavaScript parses', 'Actual axis helpers preserve unequal IST time gaps',
                       'One period control uses actual datetime bounds',
                       'Provisional, rejected, failed, performance-ineligible, numerical-only and undated points cannot form a pilot best step',
                       'Qualified step helper preserves actual clocks', 'Details link retained; no remote script or stylesheet'],
            'browser_calls': 0, 'dashboard_build_calls': 0, 'tensor_or_model_reads': 0, 'training_or_CUDA_calls': 0}


def verify_simple_data(data):
    overview = data['simple_overview']
    assert overview['schema_version'] == 1 and overview['timezone'] == 'Asia/Kolkata'
    assert {recipe['id'] for recipe in overview['recipes']} == EXPECTED
    assert len(overview['recipes']) == 4
    assert when(overview['generated_utc']) == when(data['generated_utc'])
    checked = {}
    counts = {}
    for recipe in overview['recipes']:
        assert set(recipe['charts']) == {'mfu', 'memory', 'pcie_read', 'pcie_write', 'power'}
        if recipe['id'].endswith('grpo'):
            summary = recipe.get('summary', '')
            if isinstance(summary, dict): summary = summary.get('text', '')
            assert 'no qualified complete-cycle result yet' in summary.lower()
        for metric, chart in recipe['charts'].items():
            points = chart.get('points', [])
            counts[recipe['id'] + ':' + metric] = len(points)
            assert chart['unit'] == ('W' if metric == 'power' else '%')
            if metric != 'power': assert chart.get('reference_value') == 100
            for point in points + chart.get('best_points', []):
                when(point['at_utc'])
                assert math.isfinite(point['value']) and point['value'] >= 0, point
                assert point.get('scope') and point.get('evidence'), point['id']
                for link in point['evidence']:
                    if link['path'] not in checked: checked[link['path']] = evidence_check(link)
            for point in chart.get('best_points', []):
                assert point['qualification']['pilot'] is True
                assert point['status'] not in ('provisional', 'rejected', 'failed')
                assert point.get('performance_eligible') is not False
                assert point.get('cohort'), 'Best curve must retain a matching cohort'
                if recipe['id'].endswith('grpo'):
                    assert point.get('scope') == 'complete cycle' and point.get('genuine_learner_updates', 0) > 0
            references = chart.get('references') or ([{'value': chart['reference_value'], 'evidence': chart.get('reference_evidence', [])}] if chart.get('reference_value') is not None else [])
            for reference in references:
                assert math.isfinite(reference['value']) and reference['value'] > 0
                assert reference.get('evidence'), (recipe['id'], metric, 'Hardware reference without evidence')
                for link in reference['evidence']:
                    if link['path'] not in checked: checked[link['path']] = evidence_check(link)
    return {'point_counts': counts, 'evidence_files_checked': len(checked),
            'checks': ['Four simple recipe cards; five explicit metric streams',
                       'Measured points retain actual times, finite values, scopes and evidence',
                       'Nominal capacity and allocation-specific power references retain evidence',
                       'Qualified steps exclude provisional/rejected/undated data and preserve matching cohorts',
                       'Both GRPO recipes remain unknown for qualified complete-cycle results']}


def verify_simple_browser(data, rss_limit_bytes):
    from playwright.sync_api import sync_playwright
    errors = []
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path='/usr/bin/google-chrome', headless=True,
                                         args=['--disable-gpu', '--disable-dev-shm-usage', '--disable-extensions',
                                               '--renderer-process-limit=1', '--disable-features=BackForwardCache',
                                               '--js-flags=--max-old-space-size=96'])
        page = browser.new_page(viewport={'width': 1440, 'height': 1100}, device_scale_factor=1)
        page.set_default_timeout(5000)
        page.set_default_navigation_timeout(5000)
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto((OUTPUT / 'improvement_timeline.html').as_uri(), wait_until='load')
        page.wait_for_function("document.querySelectorAll('.recipe .plot svg[data-xmin]').length === 16")
        assert page.locator('.recipe[data-recipe]').count() == 4
        assert set(page.locator('.recipe').evaluate_all('ps=>ps.map(p=>p.dataset.recipe)')) == EXPECTED
        assert page.locator('select').count() == 1, 'Simple page must have one time control'
        assert page.locator('#details-link').get_attribute('href') == './improvement_timeline_details.html'
        body = page.locator('body').inner_text()
        assert body.lower().count('no qualified complete-cycle result yet') >= 2
        assert 'IST' in body and 'Updated ' in body
        assert 'reference peaks, not proven workload limits' in body
        bounds = page.locator('.plot svg').evaluate_all('ss=>ss.map(s=>[Number(s.dataset.xmin),Number(s.dataset.xmax)])')
        assert len(bounds) == 16 and len(set(map(tuple, bounds))) == 1
        spatial = page.locator('.point').evaluate_all("ss=>ss.map(s=>({id:s.dataset.event,at:s.dataset.at,x:Number(s.dataset.x),xmin:Number(s.closest('svg').dataset.xmin),xmax:Number(s.closest('svg').dataset.xmax),left:Number(s.closest('svg').dataset.xleft),right:Number(s.closest('svg').dataset.xright)}))")
        assert spatial, 'Measured points missing from simple page'
        for point in spatial:
            stamp = int(when(point['at']).timestamp() * 1000)
            expected = point['left'] + (stamp - point['xmin']) / (point['xmax'] - point['xmin']) * (point['right'] - point['left'])
            close(point['x'], expected, 'Simple point position reflects actual time')
        for metric in ('mfu', 'memory', 'pcie_read,pcie_write'):
            plots = page.locator(f'.plot svg[data-metric="{metric}"]')
            assert plots.count() == 4
            for plot in plots.all():
                assert float(plot.get_attribute('data-ymax')) >= 100
                assert plot.locator('[data-role="hardware-reference"][data-value="100"]').count() >= 1
        for power in page.locator('.plot svg[data-metric="power"]').all():
            ymax = float(power.get_attribute('data-ymax'))
            assert ymax % 1000 == 0 and ymax >= 3150, 'Power axis uses a round watt scale above installed cap'
        assert page.locator('.plot h3').filter(has_text='Power (W)').count() == 4
        for recipe in EXPECTED:
            card = page.locator(f'.recipe[data-recipe="{recipe}"]')
            if recipe.endswith('grpo'): assert card.locator('[data-role="qualified-best"]').count() == 0
        for plot in page.locator('.plot').all():
            assert plot.locator('h3').inner_text().strip()
        assert page.locator('.value,.status,.intro').count() == 0, 'Minimal view must not restore number boxes or explanatory blocks'
        point = page.locator('.recipe[data-recipe="small_sft"] .plot[data-metric="mfu"] .point').last
        point.scroll_into_view_if_needed(); point.hover(); point.click()
        page.locator('#tip').wait_for(state='visible')
        assert page.locator('#tip a').count() > 0
        href = page.locator('#tip a').first.get_attribute('href')
        with page.expect_navigation(wait_until='load'): page.locator('#tip a').first.click()
        clicked = Path(unquote(urlparse(page.url).path))
        assert clicked.resolve() == (OUTPUT / unquote(href)).resolve()
        assert clicked.is_file()
        page.go_back(wait_until='load')
        page.wait_for_function("document.querySelectorAll('.recipe .plot svg').length === 16")
        reference = page.locator('[data-role="hardware-reference"]').first
        reference.scroll_into_view_if_needed(); reference.click()
        page.locator('#tip').wait_for(state='visible')
        assert 'Hardware reference' in page.locator('#tip').inner_text()
        assert page.locator('#tip a').count() > 0
        page.keyboard.press('Escape')
        page.locator('#window').select_option('24')
        window = page.locator('.plot svg').evaluate_all('ss=>ss.map(s=>[Number(s.dataset.xmin),Number(s.dataset.xmax)])')
        assert len(set(map(tuple, window))) == 1
        close(window[0][1]-window[0][0], 24*3600*1000, 'One period control updates all sixteen plots')
        page.locator('#window').select_option('all')
        page.screenshot(path=str(OUTPUT / 'improvement_timeline-preview.png'), full_page=True)
        for width in (720, 390):
            page.set_viewport_size({'width': width, 'height': 1000})
            assert page.locator('.recipe').count() == 4
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 2'), f'Mobile overflow at {width}px'
            page.screenshot(path=str(OUTPUT / f'improvement_timeline-simple-mobile-{width}-preview.png'), full_page=True)
        assert not errors, errors
        records = [list(map(int, line.split())) for line in subprocess.check_output(['ps','-eo','pid,ppid,rss'], text=True).splitlines()[1:]]
        descendants = {os.getpid()}
        while True:
            children = {pid for pid, parent, _ in records if parent in descendants}
            if children <= descendants: break
            descendants |= children
        rss = sum(size*1024 for pid, _, size in records if pid in descendants)
        assert rss < rss_limit_bytes, f'Simple browser verification exceeds resource allowance: {rss}'
        browser.close()
    return {'status': 'pass', 'page_errors': errors, 'spatial_points_checked': len(spatial),
            'shared_axis_bounds_milliseconds': bounds, 'process_tree_RSS_bytes_at_sample': rss,
            'process_tree_RSS_limit_bytes': rss_limit_bytes, 'clicked_evidence_path': str(clicked),
            'checks': ['Four simple cards, sixteen compact plots and one time selector',
                       'Actual unequal IST time gaps retain proportional positions',
                       'Measured values and nominal capacity references render with evidence links',
                       'Both GRPO recipes have no unsupported qualified complete-cycle curve',
                       'Point hover/click and reference click reach evidence; Escape closes tooltip',
                       'Single period control updates every plot', 'Desktop, 720px and 390px layouts have no overflow',
                       'No JavaScript errors']}


def verify_browser(data, rss_limit_bytes):
    return {'simple': verify_simple_browser(data, rss_limit_bytes),
            'details': verify_details_browser(data, rss_limit_bytes)}

def verify_watcher_guards():
    spec = importlib.util.spec_from_file_location("timeline_guard_under_test", ROOT / "benchmarks/training_perf/improvement_timeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory(prefix="timeline-independent-guards-") as directory:
        temporary = Path(directory)
        module.QUEUE = temporary / "jobs"
        module.QUEUE_STATUS = temporary / "queue-status.json"
        module.STATE = temporary / "state.json"
        job = module.QUEUE / "test-job"
        job.mkdir(parents=True)
        module.QUEUE_STATUS.write_text(json.dumps({"running": [{"label": "test-job"}]}))
        (job / "job.json").write_text(json.dumps({"gpus": list(range(6))}))
        assert module.controlled_job_running() is True
        (job / "job.json").write_text(json.dumps({"gpus": [1]}))
        assert module.controlled_job_running() is False
        module.QUEUE_STATUS.write_text(json.dumps({"running": [], "pending": [{"label": "test-job"}]}))
        (job / "job.json").write_text(json.dumps({"gpus": list(range(6))}))
        assert module.controlled_job_running() is True
        module.QUEUE_STATUS.write_text(json.dumps({"running": [{"label": "test-job"}], "budgets": {"cpu_threads": 26}}))
        (job / "job.json").write_text(json.dumps({"gpus": [], "cpu_threads": 26}))
        assert module.controlled_job_running() is True
        module.QUEUE_STATUS.unlink()
        assert module.controlled_job_running() is True
        module.QUEUE_STATUS.write_text("not valid JSON")
        assert module.controlled_job_running() is True
        module.QUEUE_STATUS.write_text(json.dumps({"running": []}))
        module.signature = lambda: ("fixture",)
        calls = []
        def forbidden_build():
            calls.append("build")
            raise AssertionError("Paused watcher attempted dashboard work before checking goal status")
        module.build = forbidden_build
        saved = sys.argv
        try:
            sys.argv = ["improvement_timeline.py", "--watch"]
            for status in ("paused", "complete"):
                module.STATE.write_text(json.dumps({"goal_status": status}))
                module.main()
        finally:
            sys.argv = saved
        assert not calls
    return {"checks": ["Full-six allocation defers refresh", "Single-card allocation permits refresh",
                       "Pending full-six reservation defers refresh", "Fully allocated CPU budget defers refresh",
                       "Missing or malformed queue snapshot defers conservatively",
                       "Paused or complete watcher exits before dashboard work"],
            "actual_queue_or_state_mutations": 0, "training_or_CUDA_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--rss-limit-mib", type=int, default=1024)
    parser.add_argument("--source-fixtures-only", action="store_true")
    parser.add_argument("--simple-source-fixtures-only", action="store_true")
    arguments = parser.parse_args()
    signal.alarm(180)
    started = time.monotonic()
    if arguments.simple_source_fixtures_only:
        report={"schema":"simple_improvement_timeline_source_verification_v1","status":"pass",
                "verified_utc":datetime.now(timezone.utc).isoformat(),"source":verify_simple_sources(),
                "CPU_affinity":sorted(os.sched_getaffinity(0)),"seconds":time.monotonic()-started,
                "browser_render_status":"Not tested; wait for root allocation after controlled comparison closes."}
        target=OUTPUT/"improvement_timeline-simple-source-validation-v1.json"
        with target.open("x") as stream:json.dump(report,stream,indent=2);stream.write("\n")
        print(json.dumps(report));return
    if arguments.source_fixtures_only:
        report={'schema':'improvement_timeline_maintenance_v3_source_fixture_verification','status':'pass',
                'verified_utc':datetime.now(timezone.utc).isoformat(),'atomic_pair':verify_atomic_loader_pair_fixtures(),
                'watcher_guards':verify_watcher_guards(),'CPU_affinity':sorted(os.sched_getaffinity(0)),
                'seconds':time.monotonic()-started,'full_data_and_browser_retest':'Deferred until controlled pair closes; previous full report preserved.'}
        target=OUTPUT/'improvement_timeline-maintenance-v3-source-validation.json'
        with target.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
        print(json.dumps(report));return
    data = read(OUTPUT / "improvement_timeline.json")
    report = {"schema": "independent_improvement_timeline_verification_v1",
              "verified_utc": datetime.now(timezone.utc).isoformat(), "status": "pass",
              "dashboard_sha256": hashlib.sha256((OUTPUT / "improvement_timeline.html").read_bytes()).hexdigest(),
              "data_sha256": hashlib.sha256((OUTPUT / "improvement_timeline.json").read_bytes()).hexdigest(),
              "dashboard_refreshed_utc": data["generated_utc"], "data": verify_data(data)}
    report["simple_data"] = verify_simple_data(data)
    report["simple_sources"] = verify_simple_sources()
    report["watcher_guards"] = verify_watcher_guards()
    if not arguments.data_only:
        report["UI"] = verify_browser(data, arguments.rss_limit_mib * 2**20)
    report["CPU_affinity"] = sorted(os.sched_getaffinity(0))
    report["seconds"] = time.monotonic() - started
    (OUTPUT / "improvement_timeline-validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "data"}, indent=2))


if __name__ == "__main__":
    main()
