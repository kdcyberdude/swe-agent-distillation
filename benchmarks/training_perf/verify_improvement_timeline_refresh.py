"""Check a metadata refresh against the retained full UI pass on frozen sources."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

from playwright.sync_api import sync_playwright
from verify_improvement_timeline import OUTPUT, ROOT, verify_data, verify_watcher_guards, read


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    signal.alarm(180)
    started = time.monotonic()
    reference = read(OUTPUT / "improvement_timeline-validation.json")
    assert reference["status"] == "pass" and reference.get("UI", {}).get("page_errors") == []
    # These are the builder's freeze hashes preceding the retained full pass.
    # Compare actual bytes before reusing controls/cohort/navigation evidence.
    frozen = {"improvement_timeline.py": "d7866488db1e289bc244ddd1cec454857f81875d6b4491a9f6c26d6bb64cb5d7",
              "improvement_timeline.html": "b86edc98e1c0c432a58c8e26ed0552797f4387ba04c782e5fdf478eeaa50ffb5"}
    for filename, expected in frozen.items():
        assert digest(ROOT / "benchmarks/training_perf" / filename) == expected, "Source changed; full UI verification is required"
    data = read(OUTPUT / "improvement_timeline.json")
    report = {"schema": "independent_improvement_timeline_refresh_verification_v1", "status": "pass",
              "verified_utc": datetime.now(timezone.utc).isoformat(), "dashboard_refreshed_utc": data["generated_utc"],
              "dashboard_sha256": digest(OUTPUT / "improvement_timeline.html"),
              "data_sha256": digest(OUTPUT / "improvement_timeline.json"), "frozen_source_sha256": frozen,
              "full_UI_reference": {key: reference[key] for key in ("verified_utc", "dashboard_sha256", "data_sha256", "UI")},
              "data": verify_data(data), "watcher_guards": verify_watcher_guards()}
    errors = []
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True,
                    args=["--disable-gpu", "--disable-dev-shm-usage", "--disable-extensions",
                          "--renderer-process-limit=1", "--disable-features=BackForwardCache",
                          "--js-flags=--max-old-space-size=96"])
        page = browser.new_page(viewport={"width": 1560, "height": 1100})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((OUTPUT / "improvement_timeline.html").as_uri(), wait_until="load")
        assert page.evaluate("TIMELINE.data.revision") == data["revision"]
        assert page.locator(".panel[data-recipe]").count() == 4
        assert page.locator("#recipe-summary tbody tr").count() == 4
        assert page.locator("#records tr").count() == report["data"]["point_count"]
        for panel in data["panels"]:
            status = page.locator(f'.panel[data-recipe="{panel["id"]}"] .status-line').inner_text()
            for value in (panel["current"], panel["next"], panel["blocking"]):
                assert value in status, "Latest recipe status does not render"
        bounds = page.locator(".chart,#activity").evaluate_all("ss=>ss.map(s=>[s.dataset.xmin,s.dataset.xmax])")
        assert len(bounds) == 5 and len(set(map(tuple, bounds))) == 1
        assert page.locator("body").inner_text().count("no qualified complete-cycle result yet") >= 2
        page.screenshot(path=str(OUTPUT / "improvement_timeline-preview.png"), full_page=True)
        page.set_viewport_size({"width": 720, "height": 1000})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+2")
        page.screenshot(path=str(OUTPUT / "improvement_timeline-mobile-preview.png"), full_page=True)
        records = [list(map(int, line.split())) for line in subprocess.check_output(["ps", "-eo", "pid,ppid,rss"], text=True).splitlines()[1:]]
        descendants = {os.getpid()}
        while True:
            children = {pid for pid, parent, _ in records if parent in descendants}
            if children <= descendants:
                break
            descendants |= children
        sampled_rss = sum(rss * 1024 for pid, _, rss in records if pid in descendants)
        assert sampled_rss < 2**31
        browser.close()
    assert not errors
    report["refresh_UI"] = {"page_errors": errors, "four_panels_rendered": True,
                             "latest_current_next_dependencies_rendered": True, "shared_datetime_bounds": bounds[0],
                             "desktop_mobile_rendered": True, "process_tree_RSS_bytes_at_sample": sampled_rss,
                             "process_tree_RSS_limit_bytes": 2**31,
                             "controls_and_evidence_navigation": "Reused full pass with independently verified identical builder/template bytes"}
    report["CPU_affinity"] = sorted(os.sched_getaffinity(0))
    report["seconds"] = time.monotonic() - started
    (OUTPUT / "improvement_timeline-refresh-validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key not in ("data", "full_UI_reference")}, indent=2))


if __name__ == "__main__":
    main()
