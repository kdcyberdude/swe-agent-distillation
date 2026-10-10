Original6 provisional observation V2 preserves V1 unchanged and adds the actual fresh saved-terminal endpoint pilot. The JSON is 110699 bytes, SHA256 `ebc5943f6000d3bb3db6103a3584e92ed19b7fb2f890d6407908f9d29de63605`.

The fresh pilot reader result reports C0-supported endpoint quality: control NLL 2.666686598707463, candidate NLL 2.6668305685369074, delta +0.00014396982944431258 and one-sided95% upper bound +0.001957532242320518, both below the original .01 margin. Each arm contains44 real examples,48 physical calls and23 repositories. Numerical accuracy, controlled performance, broader quality, equivalent-quality time, sustained stability and a hardware limit remain unqualified. The pilot makes no training update.

The observation refresh clock is exactly the actual pilot reader clock `2026-10-09T23:40:13.354341+00:00` (IST05:10:13.354341), within its actual CPU receipt. The prior runtime-closure clock `2026-10-09T23:33:17.091494+00:00` is preserved as measurement_closed_utc and through the full prior_observation pin. The actual queue start still dates the training measurement point. The actual receipt uses uppercase started_UTC/finished_UTC; the unchanged generic builder correctly falls back to this bound created_utc, so no wrapper or fabricated clock is needed.

Measured throughput remains821.671115 input tokens/s and estimated useful MFU8.9704818%, with1395.106962 W derived from same-loop board joules/time. Measured loop71.695352 s/100022.685 J, whole child105.081910 s/124754.965 J and outer queue109.643466 s are separate scopes. All original measurement/source/evidence pins, baseline unknowns and throughput_comparable:false are preserved.

Catalog publication is held for one existing source-contract issue: simple_hardware_overview.py excludes throughput_comparable:false from best points, but improvement_timeline.py selects the latest pilot-qualified default cohort without testing comparability. This new cohort would therefore become default and leave its best line empty, removing the current5.336379499% default line. Root must resolve that selection before publishing the earned-pilot mapping. No catalog, builder or template was edited or executed. Existing source_contract_verification remains verbatim as V1's contract; pilot_successor_contract_verification records the V2 joins and this blocker.

Proposed catalog entry, pending that default-selection resolution:

```json
{
  "path": "benchmarks/training_perf/research/sft31-current-replica-original6-training-resume-20261010-provisional-closed-observation-v2.json",
  "recipe": "large_sft",
  "cohort": "Original6 replica32 raw-owner candidate-only provisional observation · controlled pair absent",
  "pilot_quality_field": "fresh_pilot_training_quality_qualified",
  "primary_metric": "input_tokens_per_second",
  "throughput_comparable": false,
  "required_sha256": "ebc5943f6000d3bb3db6103a3584e92ed19b7fb2f890d6407908f9d29de63605",
  "qualification_receipt": "benchmarks/training_perf/research/sft31-current-replica-common-native-pilot-resume-20261010-pilot-reader-actual-receipt-v2.json",
  "qualification_receipt_sha256": "e42ce5ecce28fd73f9c9d3d215a394bb1d3f3f5427bbd91a8ca6a675c55c5081",
  "note": "Fresh original-margin endpoint pilot passed; operation numerical accuracy, controlled performance, broader quality, TTQ and stability remain held. Candidate-only original6 measurement; no comparable speed baseline or gain. Loop71.695s, whole child105.082s and outer queue109.643s are distinct. Current qualified default5.336% remains separate; default-cohort selection must preserve it before publishing this entry."
}
```

Actual pilot result pin: `f688c0fba5ff4027a15bdb2181a52268cdbf0964cff2e4271b5b47b0e44b7d53`; actual CPU receipt pin: `e42ce5ecce28fd73f9c9d3d215a394bb1d3f3f5427bbd91a8ca6a675c55c5081`. Preparation used only CPU46/math1, AS512MiB/<30s, 249512 bytes of source/metadata. No tensor payload, model, framework or GPU work. Root owns integration, rebuild and rendered-point/evidence verification.
