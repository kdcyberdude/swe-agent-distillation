"""Check the offline dashboard in an isolated local Chrome session."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

OUTPUT = Path(__file__).resolve().parents[2] / "benchmarks/results/training_perf"


def main():
    data = json.loads((OUTPUT / "metrics.json").read_text())
    errors = []
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True)
        page = browser.new_page(viewport={"width": 1600, "height": 1200}, device_scale_factor=1)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((OUTPUT / "dashboard.html").as_uri(), wait_until="load")
        page.wait_for_function("Array.from(document.querySelectorAll('.plotly-graph-div')).every(p=>p._fullLayout)")
        expected = sum(r["cohort"]["workload"] == "SFT" for r in data["runs"])
        assert page.locator("details").count() == expected
        assert page.locator("table").last.locator("tr").count() == len(data["runs"]) + 1
        page.screenshot(path=str(OUTPUT / "dashboard-preview.png"))
        plot = page.locator(".plotly-graph-div").first
        plot.locator(".legendtoggle").first.click()
        page.wait_for_function("document.querySelector('.plotly-graph-div').data[0].visible === 'legendonly'")
        plot.locator(".legendtoggle").first.click()
        page.wait_for_function("document.querySelector('.plotly-graph-div').data[0].visible !== 'legendonly'")
        bar = plot.locator(".barlayer path").first
        bar.scroll_into_view_if_needed()
        box = bar.bounding_box()
        # Plotly's drag overlay receives real pointer events above the SVG bars.
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.wait_for_function("document.querySelectorAll('.hoverlayer .hovertext').length > 0", timeout=5000)
        page.locator("summary").filter(has_text="e2b_six_eager_8k_r3").click()
        detail = page.locator("details[open]")
        page.wait_for_function("Array.from(document.querySelector('details[open]').querySelectorAll('.plotly-graph-div')).every(p=>Math.abs(p._fullLayout.width-p.clientWidth)<3)")
        labels = detail.locator(".plotly-graph-div").first.evaluate("(p)=>p.data[0].x")
        assert labels == [f"GPU{i}" for i in range(6)]
        page.mouse.move(0, 0)
        page.locator(".notifier-note").wait_for(state="hidden", timeout=10000)
        detail.screenshot(path=str(OUTPUT / "per-gpu-preview.png"))
        assert not errors, errors
        browser.close()
    report = {"verified_utc": datetime.now(timezone.utc).isoformat(), "status": "pass",
              "dashboard_sha256": hashlib.sha256((OUTPUT / "dashboard.html").read_bytes()).hexdigest(),
              "browser": "isolated local headless Chrome; app browser-control tool unavailable",
              "page_errors": errors, "sft_detail_sections": expected, "evidence_records": len(data["runs"]),
              "checks": ["all charts rendered", "complete evidence table", "legend toggle", "bar hover",
                         "details expansion and responsive resize", "six separate physical GPU labels"]}
    (OUTPUT / "ui-validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
