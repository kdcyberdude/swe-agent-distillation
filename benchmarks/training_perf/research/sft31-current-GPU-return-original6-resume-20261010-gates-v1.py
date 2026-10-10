"""Fresh exact two-card completed-gradient return prerequisites; no quality reuse."""
def validate(plan, pinned_record, require, sha):
    refs = plan["root_source_admission"]["GPU_return_architecture_prerequisites"]
    require(set(refs) == {"SM89", "SM120"} and all(isinstance(v, dict) for v in refs.values()),
            "Both fresh direct-GPU-return operation closures required")
    candidate = plan["GPU_return_original6"]["candidate"]
    require(candidate["sha256"] == "c98d3405ad9ce8ed64850b63f8afffe7a7b4c131bfaebae8214ee225f3a5beef"
            and sha(candidate["path"]) == candidate["sha256"], "Exact CUDA final-cast source")
    for architecture, card in (("SM89", 3), ("SM120", 0)):
        closed = pinned_record(refs[architecture], "Fresh direct-return " + architecture)
        require(closed["schema"] == "root_R32_GPU_resident_return_actual_closure_v1"
                and closed["runtime_source_archive_queue_lease_cleanup_closure_passed"] is True
                and closed["actual_CPU_GPU_pair_and_repeat_diagnostics_passed"] is True
                and closed["GPU"] == card and closed["architecture"] == architecture
                and closed["full_operations"] == 8 and closed["learner_updates"] == 0
                and closed["final_allocator_bytes"] == 0
                and all(v is False for v in closed["qualification"].values())
                and any(r["path"] == candidate["path"] and r["sha256"] == candidate["sha256"]
                        for r in closed["source_registry"]), "Fresh executed source/lifecycle/paired closure")
        receipt = pinned_record(closed["actual_receipt"], "Fresh card C0")
        scalar = pinned_record(closed["actual_scalar_report"], "Fresh card scalar")
        require(receipt["exit_code"] == 0 and receipt["reason"] == "completed" and not receipt["timed_out"]
                and receipt["gpus"] == [card] and scalar["full_operations_completed"] == 8
                and scalar["flags_restored"] and scalar["owned_allocator_cleanup_pass"]
                and scalar["final_allocator_bytes"] == 0, "Fresh actual card/flags/cleanup")
        require([c["kind"] for c in scalar["cases"]] == ["local", "global"], "Both retained cases")
        for case in scalar["cases"]:
            require([v["completed_gradient_staging_device"] for v in case["variants"]] == ["cpu", "gpu"],
                    "Current GPU-accum control and direct-return candidate")
            for v in case["variants"]:
                source = plan["GPU_return_original6"]["control_candidate"] if v["completed_gradient_staging_device"] == "cpu" else candidate
                require(v["accumulator_device"] == "gpu" and v["head_chunk"] == 32
                        and v["original_forward_code_unchanged"]
                        and v["strict_scope"]["source_inverse"]["candidate_source_path"] == source["path"]
                        and set(v["metrics"]) == {"Y", "gQ", "gK", "gV"}
                        and all(m["repeat"]["finite"] and m["repeat"]["passed"]
                                and m["CPU_staged_return_pair_diagnostic"]["finite"]
                                and m["CPU_staged_return_pair_diagnostic"]["passed"]
                                for m in v["metrics"].values()), "All16 unchanged floating pairs/repeats; exactSHA diagnostic")
    return True
