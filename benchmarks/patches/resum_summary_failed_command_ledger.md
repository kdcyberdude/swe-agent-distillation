# Failed-command summary ledger

The frozen native-32k `rich_4070` episode ultimately graded **resolved** (`LimitsExceeded` at 60 calls; grader pytest exit code 0 on `test_console.py` and `test_syntax.py`). Its first compaction still made an interim factual error: it called `rich/logging.py` successfully updated after a failed `cat <<EOF` command and before any syntax check. Later broad tests exposed the truncated file; the agent restored and re-edited it. The trace cannot establish that the first summary caused extra work.

Two isolated replays of the same archived `source_end=25` request used the existing native-32k QAT server, seed 42, temperature 0.6, top-p 0.95, and a 2,048-token output cap:

| Replay | Prompt tokens | Reserved | Output tokens | Finish | Failed command preserved? |
| --- | ---: | ---: | ---: | --- | --- |
| [Prompt instruction only](../results/resum/resum-native32k-summary-source25-replay-v1/evidence.json) | 22,047 | 24,095 | 617 | `stop` | No; edit labeled attempted/unverified |
| [Prompt plus failure ledger](../results/resum/resum-native32k-summary-source25-anchor-v1/evidence.json) | 22,208 | 24,256 | 529 | `stop` | Yes; `cat <<EOF > rich/logging.py`, exit 2, unexpected EOF, no tests run |

Both reservations are below the 32,512-token client limit. The ledger replay explicitly labels `rich/logging.py` **Attempted (unverified)** and recommends verification before further edits. Its evidence file records the archived request/event hashes, exact outgoing request and response hashes, tokenizer response, and the full short evidence block. These are summary-only replays, not agent rollouts or new grader outcomes.

`resum_summary_failed_command_ledger.patch` is an **unapplied follow-on patch** to `resum_summary_fidelity_prompt.patch`. It adds a general helper in `ContextManager` that matches `bash` tool-call IDs to nonzero `<returncode>` observations inside the interactions being summarized. It skips the expected exit-1/no-output result from a `grep` or `rg` search. It also includes Bash `command not found` and here-document diagnostics emitted with exit code 0, without calling the entire edit failed. It appends at most the three most recent findings, each with a 160-character command head, SHA256 of the complete command, exit code, and a 350-character output tail. The instruction asks the summarizer to determine whether later syntax checks or tests verified an affected edit; it does not claim every nonzero exit or zero-exit diagnostic means the edit failed. Because this block is built inside `_summary_prompt`, existing tokenizer checks and chunk selection include its cost before the model call.

Apply after the diagnostic ends and after review:

```sh
git apply benchmarks/patches/resum_summary_fidelity_prompt.patch
git apply benchmarks/patches/resum_summary_failed_command_ledger.patch
git apply benchmarks/patches/resum_unique_call_index.patch
uv run -m pytest benchmarks/tests/test_resum_context.py -q
```

In a fresh `/tmp` copy, that exact three-patch sequence applied cleanly and **15 tests passed in 1.04 seconds**. Tests cover matching tool-call/result IDs, ignoring unrelated results and literal `<returncode>` text inside output, non-string commands, expected `grep` no-match, zero-exit Bash diagnostics, bounding to three short findings, summary prompt reservation, and the separate capture-index regression. Reconstructing from archived `rich_4070` messages 2–24 preserves the same failed-cat command, exit code, and error as the successful anchor replay; neutral wording changed after that replay and has not itself been served yet. A dry run of [native32k_fidelity_retest.py](native32k_fidelity_retest.py) passed without launching a server. It uses a new experiment ID, freezes context and runner hashes, and reports whether rich's failed-cat evidence reached the accepted summary while recording all summary rejections and grader outcomes. The final ledger patch SHA256 is `3f843ca2b3c8b07994362720a9c5fb10770d3e9cd943bfe3b577289d12d61039`. The live `benchmarks/resum_context.py` remained at diagnostic SHA256 `cbcc829417468de0865f8cebbc83d90eeaefcbe4e4293b1db709f6518240efd5` throughout preparation.
