# Training optimization research: shared references and reading guide

This is a durable index of the **31 distinct URLs shared by the user on
8–12 October 2026**. Use it when starting a new session or investigating a
training or inference bottleneck. The original URLs and explicit paper versions
are preserved; separate HTML and PDF URLs remain separate entries.

Paper contents, availability and hardware applicability need verification at the
linked source. Inclusion here records a user suggestion, not a measured speedup
or a completed review. Use the current user instructions and local experiment
evidence to decide what to investigate next.

## Start with the current evidence

- Read the [optimization plan](../PLAN.md) and applicable repository instructions
  for the current priority. Plans can lag running work; inspect the corresponding
  retained receipts before relying on a status or result.
- Inspect [hardware references and accounting](../references.json) and
  [experiment results](../../results/training_perf/). Establish the actual GPU
  allocation, topology, driver, precision, shapes and measured phase times.
- Consult the existing [megakernel research notes](megakernel-resume-20261008-research.md)
  and [six-recipe research notes](six_recipe_20261012_research_v1.md) before
  repeating an investigation. Their conclusions retain their original scope.
- Choose a source because its mechanism addresses a measured bottleneck. Derive
  an upper bound on the possible whole-job gain from the affected phase's share
  of runtime before investing in an implementation.

## Project context to preserve across sessions

The training recipes are small/large SFT and small/large GRPO, with small/large
vLLM inference also measured and optimized for rollout generation. The requested
adaptations use LoRA rank **32** and a maximum of **32,768 tokens for prompt plus
generation combined**. Record actual useful context occupancy separately from
the configured cap; padding does not establish useful 32K work.

The target is sustained useful MFU of at least **25%**, verified over a continuous
**600-second interval after warm-up**, including each of its ten one-minute
windows, followed by longer stability runs. Measure memory/PCIe bandwidth and
board energy over the same interval. GPU busy percentage is not MFU, and a flat
performance graph is not evidence of a hardware limit.

Keep the official Unsloth default notebook/dataset baseline separate from the
32K adaptations and native SWE workloads. Compare matching models, allocations,
precision, objectives, batches, token masks and quality requirements. Preserve
native QAT weights/scales where required. Evaluate BF16, FP8 or lower precision
only when the hardware, implementation and numerical/quality evidence support
that change.

For GRPO, measure generation, rewards, policy evaluation and genuine learner
updates as a complete cycle. Verify finite gradients and an actual parameter
update at a positive learning rate. Generation speed alone does not qualify a
GRPO training speedup. Report training-loop speed, whole-job time and time to
equivalent quality separately.

## Reading routes

| Measured problem | Starting references | Question to resolve |
| --- | --- | --- |
| GRPO behavior, missing updates or baseline mismatch | L31: official Unsloth tutorial, then its linked notebooks and the installed trainer source | Are generation, reward grouping, advantages, masks, optimizer updates and the original schedule correct? |
| Kernel launches, intermediate memory traffic or fusion opportunities | L22: CMU slides; L30: Mirage; L02: Awesome-MegaKernel | Which launches and transfers can be removed while preserving dependencies, gradients and numerical behavior? |
| Model sharding, scheduling or communication | L26: Hazy Research article, then the linked implementation and relevant papers | Does the execution schedule overlap useful work, and do its topology and shapes fit this workstation? |
| Finding further implementation leads | L06: Cursor article; L04: Emergent Mind; L02: curated repository | Which primary papers or source implementations explain a mechanism worth testing? |
| Attention optimization | L29, shared in the attention discussion; relevant papers discovered through the index | What is the actual method, supported GPU architecture, mask/context contract and backward support? |
| A hypothesis suggested by another paper below | Its exact arXiv/ACM entry | What assumptions, workload, precision, numerical contract and hardware are required for the reported result? |

These are starting points, not claims that a paper's techniques have already been
read, implemented or shown to fit this hardware. Verify titles and mechanisms
from the actual paper. Prefer primary papers, official documentation and source
code for technical decisions; use summaries and curated lists to find them.

For peer communication, distinguish P2P capability, remote-memory correctness,
synthetic copy bandwidth and the path actually used by training. Prefer direct
GPU-to-GPU transfers; document any necessary host staging and its restriction.
Check actual owners and leases before GPU work, exclude physical GPU6 and keep
running source snapshots stable. Parallel diagnostics need disjoint resources;
controlled performance comparisons need isolation. Keep monitoring local and
quiet.

## Complete URL index

IDs follow the order in which distinct URLs were first shared. HTML/PDF pairs
may describe the same paper; do not count them as independent research evidence.

| ID | Reference |
| --- | --- |
| L01 | [arXiv 2604.19241 — HTML](https://arxiv.org/html/2604.19241) |
| L02 | [Awesome-MegaKernel — repository README](https://github.com/qhy991/Awesome-MegaKernel/blob/main/README.md) |
| L03 | [arXiv 2605.11581v1 — HTML](https://arxiv.org/html/2605.11581v1) |
| L04 | [Emergent Mind — Megakernel topic](https://www.emergentmind.com/topics/megakernel) |
| L05 | [arXiv 2512.22219v2 — HTML](https://arxiv.org/html/2512.22219v2) |
| L06 | [Cursor — Mixture of Kittens](https://cursor.com/blog/mixture-of-kittens) |
| L07 | [arXiv 2604.19241 — PDF](https://arxiv.org/pdf/2604.19241) |
| L08 | [arXiv 2511.13940v1 — HTML](https://arxiv.org/html/2511.13940v1) |
| L09 | [arXiv 2609.13585v1 — HTML](https://arxiv.org/html/2609.13585v1) |
| L10 | [arXiv 2609.15311v1 — HTML](https://arxiv.org/html/2609.15311v1) |
| L11 | [arXiv 2601.09527v1 — HTML](https://arxiv.org/html/2601.09527v1) |
| L12 | [arXiv 2603.07850 — PDF](https://arxiv.org/pdf/2603.07850) |
| L13 | [ACM DOI 10.1145/3830418.3843857 — PDF](https://dl.acm.org/doi/pdf/10.1145/3830418.3843857) |
| L14 | [arXiv 2609.40093v1 — HTML](https://arxiv.org/html/2609.40093v1) |
| L15 | [arXiv 2604.27085 — Abstract](https://arxiv.org/abs/2604.27085) |
| L16 | [arXiv 2411.12780 — Abstract](https://arxiv.org/abs/2411.12780) |
| L17 | [arXiv 2609.34340v1 — HTML](https://arxiv.org/html/2609.34340v1) |
| L18 | [arXiv 2409.09874 — PDF](https://arxiv.org/pdf/2409.09874) |
| L19 | [arXiv 2606.09200 — Abstract](https://arxiv.org/abs/2606.09200) |
| L20 | [arXiv 2602.18007 — PDF](https://arxiv.org/pdf/2602.18007) |
| L21 | [arXiv 2606.09682 — PDF](https://arxiv.org/pdf/2606.09682) |
| L22 | [CMU — Megakernel lecture slides](https://www.cs.cmu.edu/~zhihaoj2/15-779/slides/07-mega-kernel.pdf) |
| L23 | [arXiv 2609.20804 — PDF](https://arxiv.org/pdf/2609.20804) |
| L24 | [arXiv 2610.07447 — Abstract](https://arxiv.org/abs/2610.07447) |
| L25 | [arXiv 2604.15379 — Abstract](https://arxiv.org/abs/2604.15379) |
| L26 | [Hazy Research — TP Llama article](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main) |
| L27 | [arXiv 2604.16235v1 — HTML](https://arxiv.org/html/2604.16235v1) |
| L28 | [Hugging Face — Paper 2609.24972](https://huggingface.co/papers/2609.24972) |
| L29 | [arXiv 2603.05451 — Abstract](https://arxiv.org/abs/2603.05451) |
| L30 | [Mirage — GitHub repository](https://github.com/mirage-project/mirage) |
| L31 | [Unsloth — Train your own reasoning model with GRPO](https://unsloth.ai/docs/get-started/reinforcement-learning-rl-guide/tutorial-train-your-own-reasoning-model-with-grpo) |

## Turn a source into a testable next step

Record the source ID and exact paper version or code commit, the measured
bottleneck, why the mechanism fits our hardware and workload, the expected
whole-job benefit and the cheapest bounded experiment that resolves the
hypothesis. Reuse retained inputs and suitable reference results. Declare
numerical tolerances before evaluating arithmetic changes, including both
forward and backward behavior where relevant.

Keep source review, numerical qualification, pilot training quality and broader
quality separate. Retain failures and controls, and link any conclusion to the
actual receipt. Use successful functional/numerical screens to decide whether a
matched sustained run or held-out quality evaluation is justified. Update the
active plan from measured results; reading a promising paper does not establish
an optimization gain.

Keep this index focused on durable references and reading guidance. Store current
experiment status and performance claims in the plan and receipts, and append
new user-shared URLs without renumbering existing IDs.
