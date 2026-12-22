"""Text for llama.cpp's importance matrix: chat rows laid out as the model saw them.

A 4-bit file made with an importance matrix keeps more precision in the weights that the calibration text
leans on. The rows are the SFT validation split, shuffled, so the matrix comes from the same kinds of
requests the apps send (Mayek questions, translation, English chat) without reusing a training row.
llama-imatrix reads the first --chunks x 512 tokens (100 chunks: about 375 of v4's validation rows).
With its default batch of 2,048 tokens the logits over the 264,320-token vocabulary take about 2 GB, so
-b 512 keeps them to a quarter of that, and --no-ppl skips the perplexity it would compute on the way.

The seed's conversations (identity, small talk, Manipur and everyday facts) are about 1% of those rows, far
less than of what people ask the apps. --seed-rows adds every distinct chat_seed row of the training file
once, shuffled in with the rest: about a third of the rows for v4.

  python pilots/calib_text.py SFT_VAL.jsonl OUT.txt [--seed-rows SFT.jsonl]
  llama-imatrix -m model-Q8_0.gguf -f OUT.txt -o imatrix.gguf -c 512 -b 512 --chunks 100 --no-ppl --parse-special
  llama-quantize --imatrix imatrix.gguf model-bf16.gguf model-Q4_K_M.gguf Q4_K_M
"""
import json
import random
import sys


def main(src, out, seed_rows=None, seed=0):
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    n_val = len(rows)
    if seed_rows:
        seen = set()
        for r in map(json.loads, open(seed_rows, encoding="utf-8")):
            if r.get("source") == "chat_seed" and r["prompt"] not in seen:
                seen.add(r["prompt"])
                rows.append(r)
    random.Random(seed).shuffle(rows)
    open(out, "w", encoding="utf-8").write("".join(r["prompt"] + r["completion"] + "\n" for r in rows))
    print(f"{n_val} validation rows + {len(rows) - n_val} seed rows -> {out}")


if __name__ == "__main__":
    args = sys.argv[1:]
    extra = args[args.index("--seed-rows") + 1] if "--seed-rows" in args else None
    main(args[0], args[1], extra)
