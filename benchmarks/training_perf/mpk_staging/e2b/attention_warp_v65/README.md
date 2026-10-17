# Four cache positions with the original FP32 accumulation order

V63's compiled same-tree shuffle change is exact on all three actual fixtures
and passes independent scalar FP64/native controls, but its operation screen
improves only6-10%. V65 targets the remaining serial per-position work. Four
warps compute four positions concurrently. Each32-lane warp reproduces the
original128-thread dot product: four partials per lane keep their original
product/add order, stages64/32 become local adds, then stages16..1 use shuffles.
Finite score maxima can be combined across warps. The second pass processes
four probabilities together, while denominator and BF16 probability/value
accumulation retain original ascending-position order. All masks/owner stores,
softmax precision and final BF16 casts remain unchanged.

Five CPU cases include2,000 finite FP32 tree vectors, actual dot products on
V62 captured inputs, ragged group/position order, invalid fixtures and FP64
outliers. The standalone original/candidate/native2D GPU gate still requires
exact old/captured BF16 bits and independent FP64 relative-L2<=.01 and
max-error/RMS<=.1 on actual local/global/shared fixtures. Same bounded screen
and no model/quality/long-context/final600s promotion. Original runtime33 and
previous failed/successful versions remain sealed.
