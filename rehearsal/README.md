# Rehearsal of the GPU pipeline on CPU

Runs every stage of the GPU notebook with tiny settings (2 steps each, short sequences), so code that would
fail on the GPU fails here first. Needs `pilots/setup.sh` first.

```
OPTIM=adafactor rehearsal/rehearse.sh q08 Qwen/Qwen3.5-0.8B-Base   # real 0.8B, every stage
rehearsal/run_4b_shaped.sh                                          # the 4B's shapes, 4 layers
```

On a 16 GB machine AdamW's optimizer state does not fit for the 0.8B's full pretraining step; Adafactor
does (peak 8.0 GB). The 4B-shaped model (`mk_mini4b.py`: real widths, heads, tied embeddings and vocabulary,
4 layers, random weights) runs extend, SFT, MayekQA, the second pass (`pilots/make_topup.py`,
`pilots/lora_train.py --merge`), and GGUF with the notebook's importance matrix and llama-server for the SFT
model and the merged one. Its full pretraining step needs more than 16 GB, and the 0.8B rehearsal covers that
code. `peak.sh` prints each stage's peak memory.

## The notebook itself

`run_notebook.py` runs the GPU notebook's own code cells in order, as Colab's Run all does, in IPython on this
machine: Drive is a local folder, the Hub is a fake that records uploads, and a tiny Qwen3.5 (4 layers, 256
wide, random weights, the 4B's tokenizer) stands in for the 4B. The notebook's text changes only where the
script's `edits` say (sizes, step counts), and each edit must match exactly once. It goes through five Run
alls: a fresh start cut off during pretraining; a runtime reset, after which pretraining resumes from the
complete checkpoint (and removes a newer one left half uploaded, as Drive would leave it, and one cut off
mid-save) and every later stage runs, up to the tables and the upload rule; the upload with `FORCE = True`; a
reset with everything finished, where nothing is redone; and the SFT model half uploaded to Drive, where it
comes from the Hub and the second pass and its tests run again, as do an importance matrix and a test's
answers that Drive lacks.

```
python rehearsal/run_notebook.py /tmp/nb --mm-data $MM_DATA --llama /path/to/llama.cpp --tree
```

It needs IPython. The last run passed every check in about 40 minutes on this 4-core machine.
