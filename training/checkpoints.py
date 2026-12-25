"""Which checkpoints and final models are whole.

On Colab, checkpoints and final models are written to Google Drive's mount, and Drive uploads each file in the
minutes after it is written, not in the order written. A runtime that stops while Drive is uploading can leave on
Drive a checkpoint with trainer_state.json and without, say, optimizer.pt: the trainer would resume from it and,
finding no optimizer or scheduler there, start both again without a word. So every checkpoint and final model gets
a manifest.json, written after everything else, with each file's size, and only one whose files are all there at
those sizes counts. A file Drive had not finished uploading is missing or has another size.

No heavy imports: the notebook uses this too.
"""
from __future__ import annotations

import json
import os
import shutil

MANIFEST = "manifest.json"


def write_manifest(folder):
    """Lists the size of every file under `folder` in folder/manifest.json."""
    sizes = {}
    for d, _, files in os.walk(folder):
        for f in files:
            rel = os.path.relpath(os.path.join(d, f), folder)
            if rel not in (MANIFEST, MANIFEST + ".tmp"):
                sizes[rel] = os.path.getsize(os.path.join(d, f))
    tmp = os.path.join(folder, MANIFEST + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(sizes, fh, indent=0, sort_keys=True)
    os.replace(tmp, os.path.join(folder, MANIFEST))


def complete(folder):
    """True if `folder` has a manifest and every file it lists is there at the size it gives."""
    try:
        with open(os.path.join(folder, MANIFEST)) as fh:
            sizes = json.load(fh)
        return bool(sizes) and all(os.path.getsize(os.path.join(folder, f)) == n for f, n in sizes.items())
    except (OSError, ValueError, AttributeError):
        return False


def last_checkpoint(out: str, clean: bool = False) -> str | None:
    """The newest whole checkpoint in `out`, or None. With clean=True the checkpoints after it that are not whole
    (cut off while being saved, or while Drive was uploading them when the runtime stopped) are removed: left there,
    the trainer's rotation could keep one of them and remove a whole one."""
    if not os.path.isdir(out):
        return None
    ck = sorted((int(d.split("-")[1]), d) for d in os.listdir(out)
                if d.startswith("checkpoint-") and d.split("-")[1].isdigit() and os.path.isdir(os.path.join(out, d)))
    whole = [(s, d) for s, d in ck if complete(os.path.join(out, d))]
    best = whole[-1] if whole else None
    if clean:
        for s, d in ck:
            if s > (best[0] if best else -1):
                print(f"removing {os.path.join(out, d)}: not all of it is there (cut off while being saved "
                      "or uploaded)", flush=True)
                shutil.rmtree(os.path.join(out, d), ignore_errors=True)
    return os.path.join(out, best[1]) if best else None
