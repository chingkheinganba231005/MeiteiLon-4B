# Rehearsal of the GPU pipeline on CPU

Runs every stage of the GPU notebook with tiny settings (2 steps each, short sequences), so code that would
fail on the GPU fails here first. Needs `pilots/setup.sh` first.

```
OPTIM=adafactor rehearsal/rehearse.sh q08 Qwen/Qwen3.5-0.8B-Base   # real 0.8B, every stage
rehearsal/run_4b_shaped.sh                                          # the 4B's shapes, 4 layers
```

On a 16 GB machine AdamW's optimizer state does not fit for the 0.8B's full pretraining step; Adafactor
does (peak 8.0 GB). The 4B-shaped model (`mk_mini4b.py`: real widths, heads, tied embeddings and vocabulary,
4 layers, random weights) runs extend, SFT, MayekQA, GGUF and llama-server. Its full pretraining step needs
more than 16 GB, and the 0.8B rehearsal covers that code. `peak.sh` prints each stage's peak memory.
