# Actual six-group training and final evaluation costs

This addendum fills the saved token and lifecycle accounting gaps. It covers the six original TRAIN #5 (`fastapi_14301`) groups and final BASE/P6 internal evaluation on #63 (`fastapi_14360`) and #1 (`rich_3471`). The later controlled speed benchmark is separate. Earlier engineering work and optional research are outside this selected scope.

## Recorded elapsed time

| Saved UTC lifecycle anchors | Elapsed |
|---|---:|
| Group 1 registration/admission → sixth fresh resume reconciled closure | **21.417 hours** |
| Group 1 registration/admission → final evaluation terminal observation | **23.580 hours** |
| First required serving reservation → last final serving reconciliation | **23.684 hours** |

The first group anchor is the collector lease’s `started_utc`, 2026-10-04 12:54:19.901251 UTC. Sixth fresh closure is 2026-10-05 10:19:22.221826 UTC; final evaluation terminal is 12:29:09.214231 UTC. These are observed UTC enclosing spans. Setup, native audits, updates, exports, restores, checks, failures, and intervening waits are inside the spans; the records do not assign every gap to one activity. Full historical monotonic clock pairs were not saved. These values do not measure active compute or the entire earlier development effort.

## All required rollout/evaluation generation tokens

| Scope | HTTP calls | Prompt tokens | Completion tokens | Total |
|---|---:|---:|---:|---:|
| Training group 1, six rollouts | 151 | 765,758 | 63,983 | 829,741 |
| Training group 2, six rollouts | 150 | 837,692 | 62,143 | 899,835 |
| Training group 3, six rollouts | 150 | 764,146 | 47,966 | 812,112 |
| Training group 4, six rollouts | 151 | 800,316 | 61,026 | 861,342 |
| Training group 5, six rollouts | 146 | 755,843 | 49,375 | 805,218 |
| Training group 6, six rollouts | 150 | 787,785 | 64,777 | 852,562 |
| Final evaluation agent | 178 | 787,909 | 125,949 | 913,858 |
| Final evaluation frozen compactor | 11 | 133,089 | 1,118 | 134,207 |
| **Combined required generation** | **1,087** | **5,632,538** | **476,337** | **6,108,875** |

ROOT recovered evaluation usage directly from the eight unchanged saved HTTP ledgers: 178 agent calls plus 11 compactor calls, including the original retained attempts 0/2. IDs and ledger hashes match the completed evaluation. Every projected call stays within 32,768 combined tokens. The agent never read raw HTTP bodies or model/tensor payloads. The 11 compactor calls are measured independently, rather than inferred from 11 committed compactions. Warm/capacity diagnostic requests outside these episode ledgers are excluded and their complete token costs remain unknown.

## GPU reservation bookkeeping

The following are registered-start → observed-reconciliation lease intervals. Retirement can lag actual process exit. Each physical card’s overlapping intervals are unioned before adding hours. Borrowing CPU/Docker collectors have no extra GPU reservation: their serving owners are counted once. GPU busy time, achieved occupancy, energy, and money were not measured.

| Original phase | Reserved card-hours, lower–upper |
|---|---:|
| Serving setup, training collection, audit and intervening resident waits | 21.216–25.558 |
| Six update owners, including load/audit/backward/Step/export | 49.819 |
| Six original fresh restore owners | 6.959 |
| Original P1 serving synchronization | 0–1.053 |
| Final BASE/P6 and frozen-compactor serving, including setup/warm/gaps | 10.478 |
| **Union across original scope** | **88.472–93.867** |

| Physical card | Type | Reserved hours, lower–upper |
|---|---|---:|
| GPU0 | RTX5090 | 14.830–15.745 |
| GPU1 | RTX5090 | 15.032–15.947 |
| GPU2 | RTX4090 | 15.345–16.228 |
| GPU3 | RTX4090 | 15.345–16.228 |
| GPU4 | RTX4090 | 15.345–16.228 |
| GPU5 | RTX5090 | 12.576–13.491 |

Type totals: RTX 5090 **42.438–45.183 card-hours**; RTX 4090 **46.034–48.685 card-hours**. GPU6 is excluded. These totals are bounds on the selected original bookkeeping scope, not confidence intervals or utilization measurements.

Five legacy rows lack an end timestamp: initial acting/frozen actors, group 1 collector, and P1 acting/frozen synchronization actors. Known completed intervals form the lower bound; each missing interval contributes zero to that lower bound. Initial rows are bounded above by the following conflicting UPDATE1 admission; P1 rows by their saved corrected reconciliation observations. The terminal-observation proxy totals 93.639 card-hours and is explicitly **not exact**. All five endpoint alternatives are retained in the JSON.

## Failed launches and separate optimization costs

- Original group 2 infrastructure collector: **218.804 seconds** of owner bookkeeping. Its saved receipt records **zero agent HTTP calls** and six preserved failures before model calls. GPU reservations were borrowed from already-counted actors.
- Original final collector BOOT3A: **2,690.542 seconds** of owner bookkeeping before failed capture closure. Its two completed episodes remain in final evaluation, with no regeneration or duplicate token charge. The actual aborted collector execution timer is unavailable; overlapping episode durations are not added together as collector elapsed.
- Later controlled CURRENT proof: B **8,240.729 seconds**, C **2,918.557 seconds**, and **19.952 reserved card-hours** across its selected owners including failed FAST1. This is separate from original campaign totals. FAST1 held six reservations for **854.595 seconds / 1.424 card-hours** despite failing before builders/training/CUDA; the V5 FAST2 prelaunch refusal took **0.106 seconds** and acquired no reservation. Successful C’s speed score excludes those failed attempts; this accounting discloses them.
- Earlier unenumerated development failures and other optional probes are outside the saved prefix projection. Their complete historical GPU/busy/energy/token totals remain unknown; no new run can recover past busy time.

## Evidence and verification

The sealed [JSON reconstruction](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_six_campaign_cost_reconstruction_v2.json) contains all 53 projected rows (48 original, 5 separate diagnostic), per-phase and per-card unions, all five missing-end bounds, and 17 source/metadata pins. The [narrow reconstruction helper](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/reconstruct_actual_six_campaign_cost_v2.py) preserves the initial V1 classification finding and checks final CURRENT serving belongs to evaluation plus overlap union arithmetic. An independent source peer separately recomputed the totals and scopes.

Authoritative projections: [evaluation usage](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_actual_final_eight_evaluation_HTTP_usage_cost_projection_v1.json), [historical ended leases](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/ROOT_historical_ended_training_evaluation_lease_projection_v1.json), and [earlier six-group cost/quality evidence](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/reports/actual_six_cycle_reproduction_cost_quality_v1.json). The [pre-HTTP infrastructure failure receipt](/home/kd/Desktop/proj/gemma_swe/grpo_workstation_lab/experiments/FRESHHEADPP1THREEFASTAPI5ITER2/root_actual_pre_HTTP_failure_and_terminal_v1.json) supplies the zero-agent-call fact. Existing receipts were preserved; no GPU, HTTP, process, service, or lease actions were performed for this addendum.
