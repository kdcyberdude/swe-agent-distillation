Source HOLD. The real derived parser accepted 100,003 annotations although the held proposal caps them at 100,000. Its annotation check runs only when a GPU event is inserted, so trailing annotations bypass it. The synthetic reproduction took 0.0985 seconds and opened no actual trace.

All 11 existing focused checks passed in 0.0225 seconds. Fix the insertion guard in a new immutable successor; preserve V1. Actual trace attribution and root admission remain unknown. All qualification flags remain false.
