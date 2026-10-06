# Archived rich_4070 summary replay

`resum_summary_fidelity_prompt.patch` is **unapplied**. It adds one instruction to `SUMMARY_SYSTEM`: report failed commands and their effects, and call edits verified only after a syntax check or test passes. The live context file remained at SHA256 `cbcc829417468de0865f8cebbc83d90eeaefcbe4e4293b1db709f6518240efd5` during the replay. `git apply --check` passed.

`replay_summary_source25.py` reads the first accepted `rich_4070` summary request (`source_end=25`, attempt 1) from `resum-native32k-summary-diagnostic-v1`. It changes only the system prompt, tokenizes the resulting messages, checks the native 32k reservation, and sends one completion to the same QAT model with the archived temperature 0.6, top-p 0.95, seed 42, 2,048 output cap, and disabled thinking. It never loads the runner, edits the workspace, or writes to the source diagnostic directory. The procedure is:

```sh
uv run benchmarks/patches/replay_summary_source25.py \
  --base-url http://127.0.0.1:8010/v1 \
  --output-dir benchmarks/results/resum/resum-native32k-summary-source25-replay-v1
```

This exact output directory was used for the **single completed replay**. The script refuses an existing directory, so any later replay needs a fresh experiment ID. See [evidence.json](../results/resum/resum-native32k-summary-source25-replay-v1/evidence.json), `request.json`, `tokenize_response.json`, and `response.json` in that isolated directory. The evidence file records SHA256 values for the archived request and compaction event, serving config, prompt patch, outgoing request, tokenizer response, and model response.

| Check | Original compaction | Prompt replay |
| --- | ---: | ---: |
| Prompt tokens | 22,015 | 22,047 |
| Reserved prompt + 2,048 output | 24,063 | 24,095 |
| Generated tokens | 570 | 617 |
| Finish reason | `stop` | `stop` |
| Reported reasoning tokens | 0 | 0 |

The replay labels `rich/logging.py` edits **Attempted** and says they need verification, correcting the original summary's unsupported “successfully updated” claim. It still omits the failed `cat <<EOF > rich/logging.py` command (tool return code 2, unexpected EOF) and does not state that the resulting file has an unterminated string at line 282. It only alludes to shell escaping in the next-action advice. Thus the proposed prompt improves verification language but **does not pass the failed-command fidelity check** on this archived source. Do not treat this replay as an episode outcome or a repair-rate measurement.
