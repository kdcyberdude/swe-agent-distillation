"""Build deterministic retrieval probes near the measured context lengths."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from inference_bench import ROOT, MODELS, chat_prompt, write


def build(tokenizer, budget, position, seed):
    rng = random.Random(seed)
    target = rng.randrange(100000000, 1000000000)
    answer = rng.randrange(10000000, 100000000)
    ids = rng.sample(range(100000000, 1000000000), budget // 4)
    lines = [f"Record R{i}: code {rng.randrange(10000000, 100000000)}.\n"
             for i in ids if i != target]
    needle = f"Record R{target}: code {answer}.\n"

    def question(count):
        split = int(count * position)
        return ("Read this ledger and find the requested record.\n\n" +
                "".join(lines[:split]) + needle + "".join(lines[split:count]) +
                f"\nWhat is the code for record R{target}? "
                "Return only #### followed by its numeric code.")

    low, high = 0, len(lines)
    if len(chat_prompt(tokenizer, question(0))["prompt_token_ids"]) > budget:
        raise ValueError("Retrieval scaffold exceeds token budget")
    while low < high:
        middle = (low + high + 1) // 2
        if len(chat_prompt(tokenizer, question(middle))["prompt_token_ids"]) <= budget:
            low = middle
        else:
            high = middle - 1
    text = question(low)
    tokens = chat_prompt(tokenizer, text)["prompt_token_ids"]
    return {"question": text, "answer": f"#### {answer}", "seed": seed,
            "target_record": f"R{target}", "position_fraction": position,
            "prompt_tokens": len(tokens), "token_budget": budget,
            "distractor_records": low}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "models" / MODELS[0], local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [build(tokenizer, length, position, seed)
            for length in (1024, 4096, 31488) for position in (.1, .5, .9) for seed in (42, 43)]
    path = args.output / "retrieval.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tokenizer_hashes = {name: hashlib.sha256((ROOT / "models" / name / "tokenizer.json").read_bytes()).hexdigest()
                        for name in MODELS}
    if len(set(tokenizer_hashes.values())) != 1:
        raise ValueError("Generate separate probe corpora for different tokenizers")
    write(args.output / "receipt.json", {"path": str(path.resolve()), "count": len(rows),
          "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "tokenizers": tokenizer_hashes,
          "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "scope": "Synthetic exact-code retrieval at three positions and two seeds. "
                   "Expected answers remain with the CPU grader; the ledger is intended model input."})


if __name__ == "__main__":
    main()
