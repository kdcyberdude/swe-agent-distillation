# Competition-aligned E4B SFT contract

Verified against the public starter, compiler and ADK wheels on **2026-11-08**.
The [full audit](../../docs/explainers/gemma-4-competition-contract-2026-11-08.md)
contains source links, hashes, forum coverage and private-host uncertainty. This
document governs the replacement corpus; historical datasets remain unchanged.

## Controls we may submit

- One supported Gemma QAT variant, including E4B; PEFT LoRA adapters are supported.
- Declarative agents/subagents, prompts, supported skills and native tool subsets.
- Supported request settings: sampling, seed, output allowance, thinking budget
  and `include_thoughts`. Keep thoughts enabled when training with retained reasoning.
- Persistent instructions containing `{problem_description}` and optional `{hints?}`.
- The public evaluation mapping reads task time, tool/call and command limits.
  A 180-minute task allowance does not expand the competition's global budget.

## Host controls without a public submission override

- vLLM engine startup: context length, kernels, scheduler, memory utilization,
  KV cache and server parsers. Our local Python host can change them; a submitted
  archive cannot transfer those changes through the inspected schema.
- Native compaction trigger, summary prompt, event selection, retention and
  tool/result serialization. No supported submitted threshold/prompt key was found.
- Host tool implementations, verifier and scoring packages. Packaged Python skill
  scripts are supported; replacing host tools or submitting arbitrary callbacks is not.

These are findings about the inspected interface, not a claim of access to the
unpublished private scorer. Recheck the dated sources if the organizer changes it.
Local alternative compactors, 75% triggers, kernel experiments and richer memory
architectures must be labeled **experimental**, with a separate data/run identity.

## Context and compaction baseline

- Maximum **32,768 combined rendered input and generated output tokens**, including
  reasoning, tool declarations and template tokens. There is no fixed 8K reserve.
- Native trigger **14,336**, interval **15 Runner invocations**, overlap **2
  invocations**, retention **5 raw events** (pair preservation can expand the tail).
  These are not 15 tool calls. The trigger uses previous prompt usage, with a
  character-based fallback, so it is not an exact next-request token ceiling.
- Use the exact organizer Runner/compactor. Each request/target must independently
  fit 32K. Oversized requests quarantine the episode; never truncate a thought,
  tool result or historical prefix to manufacture a fitting training example.
- Re-inject the original task through persistent instructions. Continuations use
  that instruction, native compacted content and the native recent-event tail.
- The native summary prompt receives text Parts, including retained thought text.
  Structured function calls and function responses are omitted by its formatter.
  Do not add those payloads only during training: that would change deployment input.
- E4B itself generates compactions. Retain its published response reasoning and
  final summary, since ADK stores the complete returned Content. Offline factuality
  guidance is a labeled target-generation intervention; the student sees the
  unchanged native prompt. Summary checks are not factuality certification.

## Published trace preservation and Gemma format

- Restore selected records from hash-verified raw Parquet shards. Keep the original
  source revision, record identity, split and source hashes. Never read reference or
  model-patch metadata into an acting model or SFT message.
- Retain published assistant reasoning, pre-action prose, call arguments and
  historical tool observations. No hidden/unpublished reasoning is invented.
- Render with the exact E4B tokenizer/template, with thinking enabled. Use
  `reasoning_content`, which renders Gemma's native thought channel; do not insert
  generic `<think>` tags into ordinary content.
- This template renders ordinary assistant content after its calls/results.
  Therefore source pre-action prose is mapped into the thought channel **after
  explicit published reasoning and before the call**. Each span records its
  original field, source index, original/mapped hashes and new offsets. This is
  an explicit visibility/channel conversion, not the teacher's original display.
- Map source Bash calls to native `run_command`, known workspace roots to
  `/workspace`, and the terminal marker to `submit_patch`. Preserve terminal
  pre-call narration as reasoning. Post-submission source patch output/final
  narration stays in the immutable shard with a tail hash/count: it cannot be
  inserted before the already-terminal native call without leaking future data.
- No public trace command executes during conversion/replay. Observations are
  historical teacher outputs, not verified outputs of our converted commands.
- Fill an already-open Gemma thought channel in the inference prefix. Never add
  a second opener or an empty thought block before real reasoning.

## Supervision, coverage and qualification

- One exact native model decision per window: reasoning plus call, or reasoning
  plus summary. Emit **every eligible assistant decision once**, instead of an
  eight-action sample. Previous assistant turns remain conditioning in later windows.
- Mask system/user/history/tool-result/padding tokens with `-100`. Supervise only
  the final decision and its native handoff/end markers. Tool responses can occur
  inside a Gemma model turn, so role delimiters alone are an unsafe loss mask.
- Keep source-to-window linkage, exact input IDs, loss boundary, rendered/mask
  hashes, native events, summary requests/responses and complete/quarantined receipts.
- Inventory thought, target and combined lengths separately. A 32K example can
  exceed a chosen thinking/output allowance. Choose a supported serving recipe
  explicitly from that inventory; do not silently clip source reasoning.
- The current v5 recipe submits an **8,192 output ceiling** and a **16,384
  thinking budget**. Thinking still shares the output ceiling with the call/answer.
  The public compiler strips null values and restores its 16,384 output default;
  it does not expose dynamic remaining-context budgeting. A real local API screen
  rejected a 20,717-token input with 16K output reserved. The 8K ceiling fits all
  615 historical action windows in that screen. This is serving qualification,
  not evidence that the private host is identical.
- Reject each episode if an actor input plus the submitted 8K allowance exceeds
  32K, or its complete target exceeds 8K. Keep rejected evidence; do not clip it.
  The source inventory has 84 training and 10 validation thoughts above 8K,
  before counting their call tokens. Final admitted counts are measured after replay.
- Summary requests omit an explicit output cap, as the native separate request
  does. Offline target guidance requires agent-reported progress and a handoff
  quoted from the latest visible agent passage. The teacher is shown its final
  visible line as a redundant focus cue. These extra instructions are target
  generation interventions; the student still receives the native summary prompt.
  Exact handoff checks reduce stale/invented next steps; they do not prove every
  sentence of every summary is factual.
- Preserve all 129 canonical tasks **and their repositories** as this project's
  protected holdout. This is stricter than the competition's public-data permission.
  Split external validation by repository; do not choose checkpoints/mixtures on
  protected task outcomes. Broad-family coverage does not certify full API,
  difficulty, repository or hidden-task distribution coverage.
- Require CPU causality/template/mask/admission tests, a small actual E4B summary
  screen, source-preservation counts and a readable decoded viewer before training.
  Teacher-forced validation loss and publisher success do not establish task accuracy.

## Rebuild entrypoints

`rebuild_competition_corpus.py` restores the selected cohort with the
`mini-bash-to-adk-v5` conversion. `replay_adk_compaction.py` constructs
`adk-compaction-native-v5` windows with the exact host. Write each new corpus/replay
under `/alex/gemma_swe_artifacts/`; preserve old corpus/checkpoint identities.
Do not resume an old optimizer checkpoint against this changed target objective.

## Primary format and agent references

- [Google Gemma 4 format](https://ai.google.dev/gemma/docs/core/prompt-formatting-gemma4)
  defines separate thought, function-call and function-result control tokens.
- [TRL SFT](https://huggingface.co/docs/trl/sft_trainer) supports completion-only
  supervision; our exact masks avoid labeling Gemma's embedded tool results.
- [Pi compaction](https://github.com/earendil-works/pi/blob/main/packages/coding-agent/docs/compaction.md)
  is useful memory-design research, but its serializer/selection differs from the
  host and cannot substitute for native ADK conditioning in this baseline.
- [Mini-SWE's loop](https://github.com/SWE-agent/mini-swe-agent/blob/main/src/minisweagent/agents/default.py)
  is a source protocol, not evidence that downloaded traces already contain ADK
  compactions. We construct those causally using the actual Runner.
- [vLLM 0.19.1 token validation](https://docs.vllm.ai/en/v0.19.1/api/vllm/renderers/params/)
  illustrates why schema-valid output ceilings still require serving qualification.
