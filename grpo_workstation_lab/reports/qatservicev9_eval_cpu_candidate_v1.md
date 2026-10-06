# Fresh32k service9 CPU candidate

QATSERVICEV9 uses the original passing V8 serving configuration with a fresh unit, artifacts, private TMP and source pins. Its checkpoint, PP3 on physical0/1/5, max_model_len32768, rank32 adapter capacity, raw logprobs, no async scheduling and startup/post-request 32k witness are unchanged. Original V8 is stopped and its TMP is removed.

Fourteen final CPU checks and five planned-interpreter dry runs pass. The first copied parent fixture expected V7; its failure and corrected rerun are preserved. Model preflight/hash-recheck bytes are inherited, with current device/inode/size/mtime verified; no new full weight hash is claimed.

The first caller is being prepared separately as native12 on canonical validation task9, after a real hostUID public workspace bootstrap passed. Service9 and caller12 require exact independent reviews and fresh aggregate admission. GPU/Docker launches for this new service and caller remain zero. This candidate does not qualify training or task quality.
