# Small SFT: a comparable tenfold budget

The current qualified 48-update worker takes 87.159 seconds; its measured loop takes 71.647 seconds. A 10× whole-worker target is 8.716 seconds for the same 2,195,520 input tokens, six GPUs, objective and quality contract. Time to equivalent quality remains unknown.

The 15.512-second setup/warmup/export remainder already exceeds that entire target. If it stays fixed, even an infinitely fast loop can reach only 5.619× whole-worker speed; a 10× loop gives 3.843× whole-worker speed. Both this remainder and most loop cost need to change. Increasing workload length to amortize setup creates a different cohort.

The current useful MFU estimate is 25.13% of the nominal dense BF16 reference. A 10× loop at unchanged useful FLOP count would require 251.31% of that reference. The estimated ideal compute time is 18.006 seconds, above the 8.716-second total target. These are conditional accounting calculations, not a verified physics limit. A credible 10× route therefore needs supported lower precision and/or a justified reduction in useful mathematical work, alongside memory, replay and startup changes. FP8/FP4 kernel support and accuracy require evidence for each GPU family; the prior eager FP8 pair was slower and remains rejected.

Prioritize combined body/attention precision and removal of dense masked work, then attention layout/replay across SM89 and SM120. GPU1 is the last observed local producer by about 140 ms, but complete-update exposure is unknown. Profile timing and NCCL residency do not measure PCIe wire saturation. Small component gains are parked.

Full derivation, baseline/source hashes and qualification limits: [budget JSON](e2b-small-sft-current-tenfold-budget-resume-20261009-v1.json). No new training, reference GEMMs or hardware-limit claim.
