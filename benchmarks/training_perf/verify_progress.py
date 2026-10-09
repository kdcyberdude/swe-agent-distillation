"""Check E2B progress filters and plotted values against retained reports."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from playwright.sync_api import sync_playwright

OUTPUT = Path(__file__).resolve().parents[2] / "benchmarks/results/training_perf"


def main():
    data = json.loads((OUTPUT / "progress.json").read_text())
    errors = []
    records = data["runs"] + (data.get("changing_batch_diagnostic") or {}).get("records", [])
    for record in records:
        assert record["status"] in ("reference", "numerically qualified", "provisional")
        qualification = record["qualification"]
        assert qualification["training_quality"]["status"] == "unmeasured"
        assert qualification["numerical_accuracy"]["higher_precision_accuracy"] == "unmeasured"
        assert qualification["numerical_accuracy"]["exact_diagnostic"] == record["exact_diagnostic"]
        assert (record["status"] == "numerically qualified") == (record["exact_diagnostic"] == "exact diagnostic")
        assert (qualification["repeatability"]["status"] == "repeated matching captures") == bool(qualification["repeatability"]["matching_run_labels"])
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path="/usr/bin/google-chrome", headless=True)
        page = browser.new_page(viewport={"width": 1500, "height": 1400})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto((OUTPUT / "progress.html").as_uri(), wait_until="load")
        page.wait_for_function("Array.from(document.querySelectorAll('.chart')).every(p=>p._fullLayout)")
        questions = page.locator("#qualification-questions").inner_text()
        assert all(value in questions for value in ("Repeatability:", "Numerical accuracy:", "Training quality:", "Different floating-point hashes alone do not establish incorrectness"))
        assert "training quality: unmeasured" in page.locator("#qualification").inner_text()
        continuous = [r for r in data["runs"] if r["context"] == "8k" and len(r["physical_gpus"]) == 6 and r["protocol"] == "continuous"]
        if continuous:
            assert page.locator("#protocol").input_value() == "continuous"
            assert page.locator("#trajectory").evaluate("p=>p.data[0].y") == [r["scopes"]["overall"]["input_tokens_per_second"] for r in continuous]
            best_continuous = max(continuous, key=lambda r: r["scopes"]["overall"]["input_tokens_per_second"])
            assert f'{best_continuous["scopes"]["overall"]["loop_average_input_tokens_per_second"]:,.0f}' in page.locator("#loop").inner_text()
            assert "AdamW state carry" in page.locator("#protocol-note").inner_text()
            if data.get("diagnostic"):
                assert page.locator("#diagnostic").is_visible()
                page.wait_for_function("document.querySelector('#wait-image').naturalWidth > 0")
            if data.get("attention_diagnostic"):
                assert page.locator("#attention-diagnostic").is_visible()
                diagnostic = data["attention_diagnostic"]
                assert diagnostic["run"] in page.locator("#attention-caption").inner_text()
                assert f'{diagnostic["report"]["selected_attention_bmm_summed_seconds"]:.3f}' in page.locator("#attention-caption").inner_text()
                if diagnostic.get("next_target_note"):
                    assert diagnostic["next_target_note"]["next_target"] in page.locator("#attention-caption").inner_text()
                assert page.locator("#attention-evidence").get_attribute("href") == diagnostic["evidence_href"]
            if data.get("memory_diagnostic"):
                memory = data["memory_diagnostic"]
                assert page.locator("#memory-diagnostic").is_visible()
                page.wait_for_function("document.querySelector('#memory-bytes')._fullLayout")
                metrics = memory["comparison"]["metrics"]
                assert page.locator("#memory-bytes").evaluate("p=>p.data.map(t=>t.y)") == [
                    [metrics[key]["before"] / 1e9, metrics[key]["after"] / 1e9]
                    for key in ("dram__bytes_read.sum", "dram__bytes_write.sum")]
                names = {"window_vjp_4090": "Dense dP", "window_dp_4090": "Compact dP", "window_av_4090": "Compact dP + AV", "window_dq_4090": "Compact dP + AV + dQ"}
                assert page.locator("#memory-bytes").evaluate("p=>p.data[0].x") == [
                    names[memory[key]] for key in ("before_implementation", "after_implementation")]
                assert memory["source_sft_run"] in page.locator("#memory-caption").inner_text()
                for value in (metrics["dram__bytes.sum"]["before"], metrics["dram__bytes.sum"]["after"]):
                    assert f"{value / 1e9:.3f}" in page.locator("#memory-caption").inner_text()
                assert "one counter pass" in page.locator("#memory-diagnostic").inner_text()
                assert "Unprofiled six-GPU training DRAM GB/s remains unmeasured" in page.locator("#memory-diagnostic").inner_text()
                assert page.locator("#memory-evidence").get_attribute("href") == memory["evidence_href"]
                page.locator("#memory-diagnostic").screenshot(path=str(OUTPUT / "progress-memory-preview.png"))
                page.locator("#scope").select_option(str(memory["profiled_gpu"]))
                assert page.locator("#memory-diagnostic").is_visible()
                for gpu in (0, 1, 2, 3, 5):
                    page.locator("#scope").select_option(str(gpu))
                    assert not page.locator("#memory-diagnostic").is_visible()
                page.locator("#scope").select_option("overall")
                page.locator("#context").select_option("short")
                assert not page.locator("#memory-diagnostic").is_visible()
                page.locator("#context").select_option("8k")
                page.locator("#protocol").select_option("continuous")
                assert page.locator("#memory-diagnostic").is_visible()
            if data.get("full_update_diagnostic"):
                diagnostic = data["full_update_diagnostic"]
                assert page.locator("#full-update-diagnostic").is_visible()
                page.wait_for_function("document.querySelector('#full-update-bytes')._fullLayout")
                assert page.locator("#full-update-bytes").evaluate("p=>p.data.map(t=>t.y)") == [
                    [diagnostic["report"]["metrics"][key] / 1e9] for key in ("dram__bytes_read.sum", "dram__bytes_write.sum")]
                caption = page.locator("#full-update-caption").inner_text()
                assert all(value in caption for value in ("GPU3", "one GPU", "6 short-context examples", "9,581 input / 417 target", "update 2", "944.122 GB"))
                rates = page.locator("#full-update-rates").inner_text()
                report, reference = diagnostic["report"], diagnostic["hardware_reference"]
                for key in ("diagnostic_range_seconds", "diagnostic_range_dram_gb_s", "paired_unprofiled_roi_seconds", "paired_unprofiled_effective_dram_gb_s"):
                    assert f"{report[key]:.3f}" in rates
                assert f'{reference["measured_vram_gb_s"]:.3f}' in rates
                assert all(value in rates for value in ("paired effective estimate", "separate executions", "not a direct unprofiled bandwidth measurement"))
                assert page.locator("#full-update-evidence").get_attribute("href") == diagnostic["evidence_href"]
                assert all(scope["training_dram_gb_s"] is None for run in data["runs"] for scope in run["scopes"].values())
                page.locator("#full-update-diagnostic").screenshot(path=str(OUTPUT / "progress-full-update-preview.png"))
            if data.get("changing_batch_diagnostic"):
                changing = data["changing_batch_diagnostic"]
                assert page.locator("#changing-batch-diagnostic").is_visible()
                page.wait_for_function("document.querySelector('#changing-trajectory')._fullLayout")
                assert changing["fixture_sha256"] in page.locator("#changing-caption").inner_text()
                assert page.locator("#changing-evidence tr").count() == len(changing["records"])
                assert not any(r["label"].startswith("e2b_six_varying") for r in data["runs"])
                for failure in changing["failures"]:
                    assert failure["label"] in page.locator("#changing-failures").inner_text()
                    assert failure["scope"] in page.locator("#changing-failures").inner_text()
                    assert failure["label"] not in [record["label"] for record in changing["records"]]
                for scope in ("overall", "0", "1", "2", "3", "4", "5"):
                    page.locator("#changing-scope").select_option(scope)
                    assert page.locator("#changing-trajectory").evaluate("p=>p.data.map(t=>t.y)") == [
                        [row["input_tokens_per_second"] for row in record["scopes"][scope]["updates"]] for record in changing["records"]]
                    assert page.locator("#changing-trajectory").evaluate("p=>p.data.map(t=>t.x)") == [list(range(1, 13)) for _ in changing["records"]]
                    for index, record in enumerate(changing["records"]):
                        text = page.locator("#changing-evidence tr").nth(index).inner_text()
                        assert record["label"] in text and record["status"] in text
                        assert f'{record["scopes"][scope]["input_tokens_per_second"]:,.0f}' in text
                        assert record["native_reference_gate"] in text
                        assert record["qualification"]["repeatability"]["status"] in text
                        assert record["qualification"]["numerical_accuracy"]["status"] in text
                        assert "training quality: unmeasured" in text
                        if record["status"] == "provisional":
                            assert page.locator("#changing-trajectory").evaluate("(p,i)=>p.data[i].marker.symbol", index) == "triangle-up"
                page.locator("#changing-scope").select_option("overall")
                page.locator("#changing-batch-diagnostic").screenshot(path=str(OUTPUT / "progress-changing-preview.png"))
            page.evaluate("window.scrollTo(0,0)")
            page.screenshot(path=str(OUTPUT / "progress-continuous-preview.png"))
        page.locator("#protocol").select_option("reset")
        assert not page.locator("#diagnostic").is_visible()
        assert not page.locator("#attention-diagnostic").is_visible()
        assert not page.locator("#memory-diagnostic").is_visible()
        if data.get("full_update_diagnostic"):
            assert page.locator("#full-update-diagnostic").is_visible()
        if data.get("changing_batch_diagnostic"):
            assert page.locator("#changing-batch-diagnostic").is_visible()
        selected = [r for r in data["runs"] if r["context"] == "8k" and len(r["physical_gpus"]) == 6 and r["protocol"] == "reset"]
        assert page.locator("#evidence tr").count() == len(selected)
        values = page.locator("#trajectory").evaluate("p=>p.data[0].y")
        assert page.locator("#trajectory .gtitle").text_content() == "Measured trial trajectory"
        assert page.locator("#trajectory .ytitle").text_content() == "Input tokens/s"
        assert values == [r["scopes"]["overall"]["input_tokens_per_second"] for r in selected]
        best = max(selected, key=lambda r: r["scopes"]["overall"]["input_tokens_per_second"])
        assert best["label"] in page.locator("#latest").inner_text()
        page.screenshot(path=str(OUTPUT / "progress-preview.png"))
        point = page.locator("#trajectory .point").first
        point.scroll_into_view_if_needed()
        box = point.bounding_box()
        page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
        page.wait_for_function("document.querySelectorAll('#trajectory .hovertext').length > 0")
        page.locator("#scope").select_option("2")
        assert page.locator("#trajectory").evaluate("p=>p.data[0].y") == [r["scopes"]["2"]["input_tokens_per_second"] for r in selected]
        page.locator("#reference").select_option("official")
        assert page.locator("#resources").evaluate("p=>p.data[0].y") == [r["scopes"]["2"]["official_mfu_pct"] for r in selected]
        page.locator("#allocation").select_option("2")
        assert not page.locator("#memory-diagnostic").is_visible()
        assert page.locator("#scope").input_value() == "overall"
        page.locator("#context").select_option("short")
        assert page.locator("#trajectory").evaluate("p=>p.data[0].y") == [r["scopes"]["overall"]["input_tokens_per_second"] for r in data["runs"] if r["context"] == "short" and r["physical_gpus"] == [2]]
        if data.get("full_update_diagnostic"):
            assert page.locator("#full-update-diagnostic").is_visible()
        if data.get("changing_batch_diagnostic"):
            assert page.locator("#changing-batch-diagnostic").is_visible()
        page.set_viewport_size({"width": 700, "height": 1100})
        page.wait_for_function("document.querySelector('#trajectory')._fullLayout.width < 710")
        page.wait_for_function("document.querySelector('#resources').layout.grid.columns === 1")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.screenshot(path=str(OUTPUT / "progress-mobile-preview.png"))
        assert not errors, errors
        browser.close()
    report = {"status": "pass", "verified_utc": datetime.now(timezone.utc).isoformat(),
        "html_sha256": hashlib.sha256((OUTPUT / "progress.html").read_bytes()).hexdigest(),
        "data_sha256": hashlib.sha256((OUTPUT / "progress.json").read_bytes()).hexdigest(),
        "checks": ["all four charts rendered", "real trial coordinates", "fastest observed card includes provisional stages without quality promotion",
                   "continuous/reset state protocol filter", "real measured-loop average", "synchronization diagnostic scope and embedded figure", "attention profile values and cohort scope", "actual component DRAM read/write bars and source values", "component memory evidence and GPU/cohort filters", "independent single-GPU full-update bytes and separate paired estimate", "separate changing-batch coordinates, provisional stages and raw exact diagnostics", "individual GPU filter", "official compute reference", "single GPU/context filters", "responsive layout"],
        "page_errors": errors}
    (OUTPUT / "progress-ui-validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
