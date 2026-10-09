"""CPU-only schedule/accounting for the frozen six-batch SFT diagnostic."""
import hashlib
import json


class BatchSchedule:
    def __init__(self, document):
        self.varying = "batches" in document
        self.batches = document["batches"] if self.varying else [document]
        if self.varying:
            if document.get("format") != "sft_varying_batches_v1" or len(self.batches) != 6:
                raise ValueError("Changing-batch qualification requires the frozen six-batch format")
            instances = []
            for index, batch in enumerate(self.batches):
                if batch.get("batch_index") != index or len(batch["examples"]) != 6:
                    raise ValueError("Changing-batch indices and global microbatch count must be fixed")
                for example in batch["examples"]:
                    ids, start = example["input_ids"], example["loss_start"]
                    if not 0 < start < len(ids) or len(ids) - start != example["target_tokens"]:
                        raise ValueError("Supervised suffix count differs from the frozen mask")
                    if not all(type(token) is int and token >= 0 for token in ids):
                        raise ValueError("Token IDs must be nonnegative integers")
                    instances.append(example["source"]["instance_id"])
                if batch["global_input_tokens"] != sum(len(e["input_ids"]) for e in batch["examples"]) or batch["global_target_tokens"] != sum(e["target_tokens"] for e in batch["examples"]):
                    raise ValueError("Global batch token counts differ from its examples")
            if len(set(instances)) != 36:
                raise ValueError("Changing-batch fixture must contain 36 unique instances")
        self.hashes = [hashlib.sha256(json.dumps(batch, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                       for batch in self.batches]

    def index(self, repetition):
        if repetition < 0:
            raise ValueError("Repetition must include warmup 0 or a positive measured update")
        return 0 if repetition == 0 else (repetition - 1) % len(self.batches)

    def totals(self, repeats):
        return {key: sum(self.batches[self.index(rep)][key] for rep in range(1, repeats + 1))
                for key in ("global_input_tokens", "global_target_tokens")}

    def scope(self, repeats):
        return {"fixture_format": "sft_varying_batches_v1", "workload": "external masked-assistant SFT",
                "state_protocol": "separate first-batch warmup, restore initial adapters/AdamW before update1, then continuous AdamW",
                "warmup_batch_index": 0, "measured_batch_indices": [self.index(rep) for rep in range(1, repeats + 1)],
                "batch_sha256": self.hashes, "batch_digest_encoding": "SHA256 of canonical sorted-key compact JSON",
                "objective": "sum of all supervised-token losses divided by each current global batch target count",
                "quality_scope": "changing-batch numerical trajectory diagnostic; no validation accuracy or convergence claim"}


def useful_attention_flops(lengths, config, head_dims):
    total = 0
    for tokens in lengths:
        for index, (kind, dim) in enumerate(zip(config.layer_types, head_dims)):
            window = min(tokens, config.sliding_window) if kind == "sliding_attention" else tokens
            pairs = window * (window + 1) // 2 + max(0, tokens - window) * window
            total += (10 if index == 0 else 12) * config.num_attention_heads * dim * pairs
    return total
