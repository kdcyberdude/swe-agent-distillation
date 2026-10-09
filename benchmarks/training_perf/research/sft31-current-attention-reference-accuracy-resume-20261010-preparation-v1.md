# Selected-row attention reference accuracy plan

Held source-only plan; root admission and an earned cost decision are required. No tensor payload, framework, GPU or reference calculation was used to prepare it.

First scan the retained captured-native BF16 gQ and same FP32 reference to record complete nonzero and zero failing row identities. The four files total 945,686,448 bytes; a single streaming hash-and-selection pass fits a 1 GiB read limit, 512 MiB RAM and 120 seconds on CPU43. Only 283,705,344 bytes require gradient-value statistics. Keep the original 1% row and exact-zero gates. Old truncated coordinate samples do not identify the five strict-output rows; those arrays were not saved, so that scope remains unknown.

For at most two selected nonzero rows, use exact BF16 integer Q·K and gO·V dots, followed by Decimal softmax and analytic gQ at 80 and 120 digits. This is a bounded 120-second, 16 MiB selected-data calculation after integrity is established. Any additional full hashes must be budgeted separately. Precision convergence is diagnostic unless a reviewed error-bound method is added.

At singleton q0, Y=V and dQ=dK=0 are exact mathematical facts; the known tiny native residues remain failures. Internal native P/LSE is unknown. Neither the selected reference nor unchanged forward losses qualify numerical accuracy, training quality or speed.
