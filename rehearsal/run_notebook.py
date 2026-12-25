"""Run the GPU notebook itself on this CPU machine: its cells in order, as Colab's Run all does, with tiny
settings. rehearse.sh and run_4b_shaped.sh run each stage's script; this also runs what only the notebook does:
finding finished stages, resuming after a runtime reset, the tests and their tables, the upload rule and the
upload.

  python rehearsal/run_notebook.py ROOT --mm-data DIR --llama DIR [--config DIR] [--tree]

ROOT stands for Colab's disk (ROOT/content) and Drive (ROOT/content/drive). --mm-data holds the dataset's SFT,
parallel, bench and eval_sets files (pilots/env.sh's MM_DATA), --llama a CPU build of llama.cpp at the
notebook's commit, --config Qwen3.5-4B-Base's config.json and tokenizer files (downloaded when not given).
--tree runs the working tree instead of the last commit. The run goes through five Run alls:

  1. a fresh start, with pretraining cut off after its first checkpoint; then a newer checkpoint is added as
     Drive would leave one the runtime stopped uploading (trainer_state.json and manifest, no optimizer.pt), and
     one cut off mid-save;
  2. after a runtime reset: pretraining resumes from the complete checkpoint, the other two are removed, and
     everything else runs;
  3. the upload cell again with FORCE = True;
  4. after another reset, with everything finished: nothing is redone and the tables print again;
  5. with the SFT model half uploaded to Drive (DONE there, its weights not): it comes from the Hub, and the
     second pass, its files and tests run again; so do a GGUF file and a test's answers missing next to files
     made after them.

A tiny Qwen3.5 (4 layers, 256 wide, random weights, the 4B's tokenizer) stands in for the 4B, with 128-token
windows and a few steps per stage. The notebook's text is changed only as `edits` lists, and each edit must
match exactly once, so a changed notebook stops this script instead of running half-changed. Nothing is
installed except what the notebook installs itself (gguf-py, and IndicTrans2's packages in their own folder),
no secret is read and nothing is uploaded: --push is dropped, the Hub calls are fakes (the dataset comes from
a local copy and v4's GGUF files are the tiny model's), and HF_HUB_OFFLINE=1 makes any other Hub call fail.
llama-server sits behind a proxy that caps every answer at 16 tokens, so the tests take minutes. Drive's API
is not installed here, so the notebook's emptying of Drive's trash (training/drive_trash.py) takes its
warning path; tests/test_training.py runs the emptying itself against a fake Drive.
"""
import argparse, fnmatch, json, os, shutil, subprocess, sys, threading, time, types
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(HERE)
sys.path.insert(0, REPO_DIR)
from training.checkpoints import complete  # noqa: E402
NB = os.path.join(REPO_DIR, "notebooks", "meiteilon_4b_gpu.ipynb")
DATASET = "Chingkheinganba/mayek-llm-data"
CPT = "cpt/qwen35-mayek16k"
V5_ARGS = ("--reword 0.5 --seed-think --pivot-frac 0.4 --contrast 96 --casual 112 --fix-spelling --register-twins "
           "--web-spelling 0.25 --web-twins --told-rare 32 --told-cross")
SEQ, MICRO, ACCUM, STEPS, SAVE = 128, 1, 2, 6, 2
CAP = 16
CHECKOUT = "run(f\"cd {REPO} && git fetch -q origin && git checkout -q --detach {ref} && git log -1 --format='repo at %h %s'\")"

PROXY = r'''#!PYTHON
"""llama-server behind a proxy that caps each answer at CAP tokens (rehearsal/run_notebook.py)."""
import http.server, json, os, signal, subprocess, sys, threading, urllib.error, urllib.request
args = sys.argv[1:]
i = args.index("--port")
port = int(args[i + 1])
args[i + 1] = str(port + 1000)
real = subprocess.Popen([REAL] + args)


class H(http.server.BaseHTTPRequestHandler):
    def fwd(self, method):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        if body and method == "POST":
            try:
                d = json.loads(body)
                keys = [k for k in ("n_predict", "max_tokens", "max_completion_tokens") if k in d]
                for k in keys:
                    if d[k] is None or d[k] < 0 or d[k] > CAP:
                        d[k] = CAP
                if not keys:
                    d["n_predict"] = CAP
                body = json.dumps(d).encode()
            except (ValueError, TypeError, AttributeError):
                pass
        req = urllib.request.Request(f"http://127.0.0.1:{port + 1000}{self.path}", data=body, method=method,
                                     headers={"Content-Type": self.headers.get("Content-Type", "application/json")})
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                code, ctype, data = r.status, r.headers.get("Content-Type", "application/json"), r.read()
        except urllib.error.HTTPError as e:
            code, ctype, data = e.code, e.headers.get("Content-Type", "application/json"), e.read()
        except OSError:
            code, ctype, data = 503, "application/json", b'{"status":"starting"}'
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.fwd("GET")

    def do_POST(self):
        self.fwd("POST")

    def log_message(self, *a):
        pass


def stop(*a):
    real.terminate()
    real.wait()
    os._exit(0)


signal.signal(signal.SIGTERM, stop)
threading.Thread(target=lambda: (real.wait(), os._exit(1)), daemon=True).start()
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


class Tee:
    """Keeps what is printed, so a phase can be checked for what the notebook and its commands said."""

    def __init__(self, s):
        self.s, self.buf = s, []

    def write(self, x):
        self.s.write(x)
        self.buf.append(x)
        return len(x)

    def flush(self):
        self.s.flush()

    def __getattr__(self, k):
        return getattr(self.s, k)

    def take(self):
        t, self.buf = "".join(self.buf), []
        return t


class FakeHub:
    """The notebook's Hub calls: the dataset from a local copy, model repos only as a test puts them there, v4's
    GGUF files from the paths given, and uploads recorded, never sent."""

    def __init__(self, mirror):
        self.mirror, self.models, self.v4, self.uploads = mirror, {}, {}, []

    def snapshot_download(self, repo_id, repo_type=None, local_dir=None, allow_patterns=None, **kw):
        if repo_type == "dataset":
            assert repo_id == DATASET, repo_id
            n = 0
            for dp, _, fs in os.walk(self.mirror):
                for f in fs:
                    src = os.path.join(dp, f)
                    rel = os.path.relpath(src, self.mirror)
                    if allow_patterns and not any(fnmatch.fnmatch(rel, p) for p in allow_patterns):
                        continue
                    n += 1
                    dst = os.path.join(local_dir, rel)
                    if os.path.lexists(dst):
                        continue
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    if os.path.getsize(src) > 50e6:   # read-only inputs; the notebook may write next to the rest
                        os.symlink(os.path.realpath(src), dst)
                    else:
                        shutil.copy(src, dst)
            assert n, f"no dataset file matches {allow_patterns}"
            return local_dir
        if repo_id in self.models:
            shutil.copytree(self.models[repo_id], local_dir, dirs_exist_ok=True)
            return local_dir
        raise FileNotFoundError(f"rehearsal: {repo_id} is not on the Hub")

    def hf_hub_download(self, repo_id, filename, revision=None, local_dir=None, **kw):
        dst = os.path.join(local_dir, filename)
        if not os.path.lexists(dst):
            os.symlink(self.v4[filename], dst)
        return dst

    def api(self):
        hub = self

        class Api:
            def create_repo(self, repo_id, private=None, exist_ok=False, **kw):
                assert private, "the upload repo must be private"
                hub.uploads.append(("create_repo", repo_id))

            def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message=None, **kw):
                assert os.path.getsize(path_or_fileobj) > 0, path_or_fileobj
                hub.uploads.append(("upload_file", repo_id, path_in_repo, path_or_fileobj))

            def upload_folder(self, folder_path, path_in_repo, repo_id, allow_patterns=None, **kw):
                files = [f for f in os.listdir(folder_path)
                         if any(fnmatch.fnmatch(f, p) for p in (allow_patterns or ["*"]))]
                assert files, folder_path
                hub.uploads.append(("upload_folder", repo_id, path_in_repo, len(files)))

            def model_info(self, repo_id, files_metadata=False, **kw):
                sib = [SimpleNamespace(rfilename=u[2], size=os.path.getsize(u[3])) for u in hub.uploads
                       if u[0] == "upload_file" and u[1] == repo_id]
                return SimpleNamespace(sha="0" * 40, siblings=sib)

        return Api


def prepare(a, root):
    """The dataset copy, Qwen3.5-4B-Base's config and the tiny model, made once under ROOT."""
    from huggingface_hub import snapshot_download

    mirror = f"{root}/hub_dataset"
    if not os.path.exists(f"{mirror}/{CPT}/meta.json"):
        big = ("translit", "replay-en", "replay-math")
        snapshot_download(DATASET, repo_type="dataset", local_dir=mirror, token=False,
                          allow_patterns=[f"{CPT}/meta.json", f"{CPT}/*-val.bin", "tokenizers/Qwen3.5-2B-mayek16k/*"]
                          + [f"{CPT}/{s}-train.bin" for s in ("native", "parallel", "bridge")])
        for s in big:   # the big streams: their validation part stands in
            shutil.copy(f"{mirror}/{CPT}/{s}-val.bin", f"{mirror}/{CPT}/{s}-train.bin")
        for d, pats in (("sft", ["sft_v3_nollama*"]), ("parallel", ["bpcc_*.jsonl"]), ("eval_sets", ["*"]),
                        ("bench", ["*"])):
            os.makedirs(f"{mirror}/{d}", exist_ok=True)
            for f in os.listdir(f"{a.mm_data}/{d}"):
                if any(fnmatch.fnmatch(f, p) for p in pats):
                    os.symlink(os.path.realpath(f"{a.mm_data}/{d}/{f}"), f"{mirror}/{d}/{f}")
    cfg = a.config or f"{root}/base_config"
    if not os.path.exists(f"{cfg}/config.json"):
        snapshot_download("Qwen/Qwen3.5-4B-Base", local_dir=cfg, token=False,
                          allow_patterns=["config.json", "tokenizer*", "vocab.json", "merges.txt", "*.jinja"])
    tiny = f"{root}/tiny_base"
    if not os.path.exists(f"{tiny}/config.json"):
        import torch
        from transformers import AutoTokenizer
        from transformers.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        t = dict(json.load(open(f"{cfg}/config.json"))["text_config"])
        t.update(hidden_size=256, intermediate_size=512, num_hidden_layers=4, layer_types=t["layer_types"][:4],
                 num_attention_heads=2, num_key_value_heads=1, linear_num_key_heads=2, linear_num_value_heads=4,
                 tie_word_embeddings=True)
        c = Qwen3_5TextConfig(**{k: v for k, v in t.items() if k not in ("model_type", "architectures")})
        torch.manual_seed(0)
        Qwen3_5ForCausalLM(c).to(torch.bfloat16).save_pretrained(tiny)
        AutoTokenizer.from_pretrained(cfg).save_pretrained(tiny)
    proxy = f"{root}/llama-server-capped"
    with open(proxy, "w") as f:
        f.write(PROXY.replace("PYTHON", sys.executable).replace("REAL", repr(f"{a.llama}/build/bin/llama-server"))
                .replace("CAP", str(CAP)))
    os.chmod(proxy, 0o755)
    return mirror, tiny, proxy


def edits(a, tiny, proxy):
    e = [
        ("SFT_V5_ARGS = None", f"SFT_V5_ARGS = {a.v5_args!r}"),
        ("CPT_TOKENS = 200_000_000", f"CPT_TOKENS = {SEQ * MICRO * ACCUM * STEPS}"),
        ("SEQ = 2048", f"SEQ = {SEQ}"),
        ("SAVE_EVERY = 80 ", f"SAVE_EVERY = {SAVE} "),
        ("SFT_SAVE_EVERY = 2500", "SFT_SAVE_EVERY = 2"),
        ("assert gpu_mem > 70,", "pass  # rehearsal on a CPU; the notebook has: assert gpu_mem > 70,"),
        ("MICRO, ACCUM = 8, 16", f"MICRO, ACCUM = {MICRO}, {ACCUM}"),
        ('BASE, TAG = "Qwen/Qwen3.5-4B-Base",', f"BASE, TAG = {tiny!r},"),
        ('os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")', "pass  # rehearsal: no secret is read"),
        ('run(\'pip install -q -r requirements.txt bitsandbytes "transformers==5.27.1" "trl==1.20.0" "peft==0.22.0"\')',
         "pass  # rehearsal: installed here already"),
        ('run("pip install -q flash-linear-attention causal-conv1d --no-build-isolation")', "pass  # CUDA only"),
        ("--max-steps 400 --lr 3e-4", "--max-steps 2 --lr 3e-4"),
        ("--eval-every 100 --save-every 200 --keep {KEEP}", "--eval-every 1 --save-every 1 --keep {KEEP}"),
        ('f"--push {HF_USER}/{TAG}-cpt"', 'f""'),
        ('f"--push {HF_USER}/{TAG}-sft-v5"', 'f""'),
        ("--epochs 2 --lr 1e-5", "--epochs 2 --max-steps 4 --max-train-rows 256 --lr 1e-5"),
        ('--merge {CKPT}/{TAG}-sft-v5-top/final"', '--merge {CKPT}/{TAG}-sft-v5-top/final --max-rows 16"'),
        ('[f"{LC}/build/bin/llama-server", "-m"', f'[{proxy!r}, "-m"'),
    ]
    if a.tree:
        e.append((CHECKOUT, 'print("rehearsal: the working tree")'))
    return e


def cells(root, eds):
    nb = json.load(open(NB, encoding="utf-8"))
    out = [(i, "".join(c["source"]).replace("/content", f"{root}/content")) for i, c in enumerate(nb["cells"])
           if c["cell_type"] == "code"]
    for old, new in eds:
        hits = [k for k, (_, s) in enumerate(out) if old in s]
        n = sum(s.count(old) for _, s in out)
        if n != 1:
            raise SystemExit(f"edit {old!r} matches {n} times in the notebook; update rehearsal/run_notebook.py")
        i, s = out[hits[0]]
        out[hits[0]] = (i, s.replace(old, new))
    return out


def run_all(cs, label, tee, expect_fail=None):
    """One Run all in a new kernel: nothing carried over from the last one, as after a runtime reset."""
    from IPython.core.interactiveshell import InteractiveShell

    InteractiveShell.clear_instance()
    sh = InteractiveShell.instance()
    t0 = time.time()
    for i, src in cs:
        print(f"\n===== {label}: cell {i}  {time.strftime('%H:%M:%S')}", flush=True)
        r = sh.run_cell(src, store_history=False)
        if not r.success:
            if i == expect_fail:
                print(f"===== {label}: cell {i} stopped, as this test means it to", flush=True)
                return sh, tee.take()
            raise SystemExit(f"{label}: cell {i} failed: {r.error_in_exec or r.error_before_exec!r}")
    if expect_fail is not None:
        raise SystemExit(f"{label}: cell {expect_fail} was meant to stop and did not")
    print(f"===== {label}: done in {(time.time() - t0) / 60:.1f} min", flush=True)
    return sh, tee.take()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--mm-data", default=os.environ.get("MM_DATA"))
    ap.add_argument("--llama", default=os.environ.get("LLAMA"))
    ap.add_argument("--config", default=None, help="dir with Qwen3.5-4B-Base's config.json and tokenizer files")
    ap.add_argument("--v5-args", default=V5_ARGS)
    ap.add_argument("--tree", action="store_true", help="the working tree instead of the last commit")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    os.makedirs(root, exist_ok=True)
    assert a.mm_data and a.llama, "--mm-data and --llama (or MM_DATA and LLAMA) are needed"
    mirror, tiny, proxy = prepare(a, root)

    # from here on nothing may reach the Hub: subprocesses inherit these
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1",
                      PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"])
    os.environ.pop("HF_TOKEN", None)
    import huggingface_hub

    hub = FakeHub(mirror)
    huggingface_hub.snapshot_download = hub.snapshot_download
    huggingface_hub.hf_hub_download = hub.hf_hub_download
    huggingface_hub.HfApi = hub.api()
    try:
        import google
    except ImportError:
        google = sys.modules["google"] = types.ModuleType("google")
    colab = types.ModuleType("google.colab")

    def no_secret(k):
        raise RuntimeError("rehearsal: no secret is read")

    colab.drive = SimpleNamespace(mount=lambda p, **k: os.makedirs(f"{p}/MyDrive", exist_ok=True))
    colab.userdata = SimpleNamespace(get=no_secret)
    colab.auth = SimpleNamespace(authenticate_user=lambda: None)   # Drive's API itself is not installed here
    google.colab = sys.modules["google.colab"] = colab

    content, drive = f"{root}/content", f"{root}/content/drive"
    repo, ckpt = f"{content}/MeiteiLon-4B", f"{drive}/MyDrive/meiteilon4b_ckpt"
    tag = "qwen3.5-4b-mayek16k"
    st = {s: f"{ckpt}/{tag}-{s}" for s in ("embed", "cpt", "sft-v5", "sft-v5-top")}
    out, res, work = f"{ckpt}/gguf", f"{ckpt}/results", f"{content}/work"
    hub.v4 = {"meiteilon-2b-v4-Q8_0.gguf": f"{out}/meiteilon-4b-Q8_0.gguf",
              "meiteilon-2b-v4-Q4_K_M.gguf": f"{out}/meiteilon-4b-Q4_K_M.gguf"}

    def reset(keep_drive=True):
        # a new runtime: /content is wiped, Drive stays; then what Colab gives back before Run all
        os.chdir(root)
        if os.path.isdir(content):
            for n in os.listdir(content):
                if not (keep_drive and n == "drive"):
                    p = f"{content}/{n}"
                    shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        os.makedirs(content, exist_ok=True)
        subprocess.run(["git", "clone", "-q", REPO_DIR, repo], check=True)
        if a.tree:
            files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=REPO_DIR, check=True,
                                   capture_output=True, text=True).stdout.split("\0")
            for f in filter(None, files):
                if os.path.isfile(f"{REPO_DIR}/{f}"):
                    os.makedirs(os.path.dirname(f"{repo}/{f}"), exist_ok=True)
                    shutil.copy2(f"{REPO_DIR}/{f}", f"{repo}/{f}")
        os.symlink(a.llama, f"{content}/llama.cpp")   # the notebook builds it with CUDA; here it is built

    def stamps():
        files = [f"{st[s]}/DONE" for s in st if os.path.exists(f"{st[s]}/DONE")]
        files += [f"{out}/{f}" for f in os.listdir(out)] if os.path.isdir(out) else []
        return {f: os.path.getmtime(f) for f in files}

    def check(ok, what):
        print(("PASS " if ok else "FAIL ") + what, flush=True)
        if not ok:
            raise SystemExit("rehearsal failed: " + what)

    tee = sys.stdout = Tee(sys.stdout)
    base = edits(a, tiny, proxy)
    cs = cells(root, base)
    report = []

    # 1. fresh start; pretraining is cut off once its first checkpoint is complete
    reset(keep_drive=False)

    def cut():
        target = f"{st['cpt']}/checkpoint-{SAVE}/manifest.json"
        while not os.path.exists(target):
            time.sleep(0.05)
        subprocess.run(["pkill", "-9", "-f", "training.cpt --model .* --stage full"])

    threading.Thread(target=cut, daemon=True).start()
    _, log = run_all(cs, "1 fresh, cut off", tee, expect_fail=9)
    check("cannot be emptied from Drive's trash" in log, "1: without Drive's API the trash warning is printed and the run goes on")
    check(not any(n.startswith("checkpoint-") for n in os.listdir(st["embed"])),
          "1: the embedding stage keeps only its final model on Drive")
    check(os.path.exists(f"{st['embed']}/DONE") and not os.path.exists(f"{st['cpt']}/DONE")
          and complete(f"{st['embed']}/final") and complete(f"{st['cpt']}/checkpoint-{SAVE}"),
          "1: the embedding stage finished; pretraining stopped with a complete checkpoint")
    # a newer checkpoint that the runtime left half uploaded (Drive has its trainer_state.json and manifest, not its
    # optimizer.pt), and one cut off while it was being saved
    shutil.copytree(f"{st['cpt']}/checkpoint-{SAVE}", f"{st['cpt']}/checkpoint-{SAVE + 1}")
    os.remove(f"{st['cpt']}/checkpoint-{SAVE + 1}/optimizer.pt")
    os.makedirs(f"{st['cpt']}/checkpoint-{SAVE + 3}")
    open(f"{st['cpt']}/checkpoint-{SAVE + 3}/model.safetensors", "wb").write(b"\0" * 64)
    report.append("1 fresh start, cut off after a checkpoint")

    # 2. runtime reset, Run all: resume, then every later stage
    reset()
    _, log = run_all(cs, "2 resume", tee)
    check(f"resuming from {st['cpt']}/checkpoint-{SAVE}" in log
          and all(f"removing {st['cpt']}/checkpoint-{n}" in log for n in (SAVE + 1, SAVE + 3)),
          "2: pretraining resumed from the complete checkpoint; the half-uploaded and cut-off ones were removed")
    check(all(os.path.exists(f"{st[s]}/DONE") and complete(f"{st[s]}/final") for s in ("cpt", "sft-v5", "sft-v5-top")),
          "2: all stages finished, each final model with its manifest")
    check(not os.path.exists(st["embed"]) and not any(n.startswith("checkpoint-") for s in ("cpt", "sft-v5")
                                                        for n in os.listdir(st[s])),
          "2: the embedding stage and the checkpoints were removed from Drive")
    gg = [f"meiteilon-{m}-{q}.gguf" for m in ("4b", "4b-top") for q in ("Q8_0", "Q4_K_M", "imatrix")]
    check(all(os.path.exists(f"{out}/{f}") for f in gg), "2: Q8_0, Q4_K_M and the matrix for both 4Bs")
    check("upload:" in log, "2: the upload rule ran")
    n_up = len(hub.uploads)
    report.append(f"2 resumed and finished; uploads without FORCE: {n_up}")

    # 3. the upload cell with FORCE = True
    cs3 = cells(root, base + [("FORCE = False", "FORCE = True")])
    sh, log = run_all(cs3, "3 FORCE", tee)
    up = [u for u in hub.uploads[n_up:] if u[0] == "upload_file"]
    check(sorted(u[2] for u in up) == sorted(f"meiteilon-4b-{s}.gguf" for s in ("Q4_K_M", "Q8_0", "imatrix"))
          and any(u[0] == "upload_folder" for u in hub.uploads[n_up:]), "3: three GGUF files and the results uploaded")
    report.append("3 FORCE: uploaded " + ", ".join(f"{u[2]} <- {os.path.basename(u[3])}" for u in up))

    # 4. runtime reset with everything finished
    before = stamps()
    reset()
    _, log = run_all(cs, "4 all done", tee)
    check(stamps() == before, "4: nothing was trained, converted or quantized again")
    check("upload:" in log, "4: the tables and the upload rule ran again")
    report.append("4 reset after the end: nothing redone")

    # 5. the runtime stopped while Drive was uploading the SFT model: DONE is there, its weights are not. The SFT
    #    model comes from the Hub (pushed before DONE), and the second pass and its files are made again from it
    shutil.copytree(f"{st['sft-v5']}/final", f"{root}/hub/{tag}-sft-v5", dirs_exist_ok=True)
    hub.models[f"Chingkheinganba/{tag}-sft-v5"] = f"{root}/hub/{tag}-sft-v5"
    os.remove(f"{st['sft-v5']}/final/model.safetensors")
    shutil.rmtree(st["sft-v5-top"])
    # and Drive got the 4B's Q4_K_M and one test's .done marker, not the 4B's importance matrix or that test's answers
    os.remove(f"{out}/meiteilon-4b-imatrix.gguf")
    os.remove(f"{res}/who_4b-q8.json")
    for f in os.listdir(out):
        if f.startswith("meiteilon-4b-top-"):
            os.remove(f"{out}/{f}")
    for f in os.listdir(res):   # its answers, and the score tables that hold them
        if "_4bt-" in f or f in ("mayekqa.json", "mayekqa_para.json", "mayekqa_web.json", "mayekqa_native.json"):
            os.remove(f"{res}/{f}")
    reset()
    _, log = run_all(cs, "5 SFT from the Hub", tee)
    check("not all of it is on Drive" in log and os.path.exists(f"{work}/{tag}-sft-v5/model.safetensors")
          and os.path.exists(f"{st['sft-v5-top']}/DONE"),
          "5: the half-uploaded SFT model was taken from the Hub, and the second pass made again from it")
    check(all(os.path.exists(f"{out}/{f}") for f in gg) and os.path.exists(f"{res}/who_4b-q8.json"),
          "5: the GGUF files and the test answers missing from Drive were made again")
    report.append("5 SFT model half uploaded to Drive: taken from the Hub; second pass, its files and tests made again")

    sys.stdout = tee.s
    print("\nREHEARSAL OK\n" + "\n".join(report))


if __name__ == "__main__":
    main()
