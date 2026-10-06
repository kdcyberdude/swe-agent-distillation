# Paper and available code

Checked 2026-09-28 against the [ReSum paper](https://arxiv.org/html/2509.13313)
and the authors' [WebResummer repository](https://github.com/Alibaba-NLP/DeepResearch/tree/main/WebAgent/WebResummer).
The authors publish [ReSum inference and evaluation code](https://github.com/Alibaba-NLP/DeepResearch/tree/main/WebAgent/WebResummer/src),
including `run_resum.sh`, `react_agent.py`, and `summary_utils.py`. The listed
`src` tree has no ReSum-GRPO trainer or RL configuration, and its README gives
an inference/evaluation quick start. This is evidence about this official
directory, not proof that no training implementation exists anywhere. A search
result for a different 2026 paper titled “ReSum: Synergizing LLM Reasoning and
Summarization with Reinforcement Learning” must not be mistaken for the code of
arXiv:2509.13313.

The paper describes periodic external summarization, resetting working
history to the original query plus summary, and broadcasting one normalized
final-trajectory advantage across its segments. Its reported web-agent RL
configuration uses the rLLM framework, group size **8**, batch size **64**,
learning rate **2e-6**, four epochs, and a **32K total** token rollout budget
with up to 60 tool calls for ReSum-GRPO. See [method](https://arxiv.org/html/2509.13313#S3.SS3)
and [Appendix D.2](https://arxiv.org/html/2509.13313#A4.SS2).

This lab's required Gemma 4 QAT checkpoint, rank-32 LoRA, **K=6**, local
software-patch tasks, and **32,768 combined input + reasoning + output** single-call ceiling
are a transfer experiment, not a literal reproduction of the paper's model,
data, group size, or token budget. Separate paper-method fidelity from local
task quality; do not claim the paper's web-search accuracy has been reproduced.

The user superseded the earlier 65,536 combined target on 2026-10-01. The
capacity boundary is now 16,384 input + 16,384 output, with templates and
special tokens counted in that total. The source-bound goal is
`grpo_workstation_lab/GOAL.md`.
