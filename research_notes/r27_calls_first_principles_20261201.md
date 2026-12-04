# Why r27's call penalties did not cut calls, worked from the numbers (2026-12-01)

## 1. Where one update's signal goes (measured, groups g135-g138, D1 settings)

| Turn kind | Turns | Share of the advantage mass | Push per token |
|---|---|---|---|
| Read-only calls past 1.5x the parent's calls | 548 | 56% | -0.77 (down) |
| Other commands (tests, earlier reads) | 379 | 24% | +0.06 |
| Text notes | 59 | 14% | -0.03 |
| Edits | 46 | 6% | +0.23 |
| **submit_patch** | **4** | **0.3%** | **-0.94 (down)** |

## 2. Why pushing reads down does not shorten attempts

- An attempt ends only when the model calls `submit_patch`. Edits, tests and notes do not end it.
- Lowering the probability of a read moves that probability to the other choices in proportion to their current share.
  - At late states `submit_patch` has a share of under 1%: in 200-call attempts it was not chosen once in about 165 late turns.
  - Edits, tests and notes therefore take almost all of what reads lose.
  - The attempt still runs to 200 calls.
- The model submits only after the harness says "budget exhausted (200 calls)".
- With AdamW the size of each step is set by the learning rate, not by the size of the penalty. Doubling the penalties (D1) only changed the mix. The mix was already 56% "read less" and 0.3% "submit".

## 3. Where the rewards carry no signal at all (simulated, parent 23 calls)

| Group | Rewards | Advantages |
|---|---|---|
| 4 solves at 60/120/170/200 calls, D1 | 0.69, 0.25, 0.25, 0.25 | +0.33, -0.11, -0.11, -0.11 |
| 4 solves at 60/120/170/200 calls, linear solve reward | 0.88, 0.61, 0.39, 0.25 | +0.35, +0.08, -0.15, -0.28 |
| 4 solves all at 200 calls (either) | all 0.25 | **all 0** |
| 1 solve at 200 + 3 failures at 200 | 0.25, -2.4, -2.4, -2.4 | **+1.99** to the solve, on every token, including ~165 calls of reading after the fix |

- Half of the tasks in g135-g138 had all four attempts solved at the 200-call floor: zero signal.
- A long solve among failures reinforces its useless late reading.

## 4. The fact that gives an exact target

- 23 of 56 recent solved attempts had a state where the final patch was already in place and a command had just run clean (exit 0, no failure).
- Submitting there gives the same patch, so the same solve.
- Several attempts reached that state at call 34-39 and then read until 200.

## 5. Changes (commit f346531c705, applied after the wave from g139)

1. **Hindsight submit.** At that state in each solved attempt, `submit_patch` is trained as a target, with weight 0.03 of the group's weighted tokens.
   - About 0.8 such states per group of 8 attempts.
   - At the start it is about a third of the loss: target tokens near -log p = 3, against an update loss of about 0.13.
   - It shrinks as the model learns it.
2. **No credit after the fix.** In that attempt, the turns from that state on get no credit for the solve: they did not change the patch.
3. **Solves fall evenly** from 1.0 (at 1.5x the parent's calls) to 0.25 (at 200). There is no plateau at the floor.

## 6. What should happen, and the checks

- Share of practice attempts that submit before 200, by drawing policy: now about 20%. Expect it to rise by a few points per wave.
- Median calls should fall below 150 within about 3 waves.
- Risk: premature submits on unsolved tasks. Watch practice solves; revert if under 15% for two waves.
