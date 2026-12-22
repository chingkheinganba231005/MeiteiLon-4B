"""One markdown table of every pilot arm that has results in $PILOT_OUT (files written by run_arm.sh)."""
import json

from paths import OUT

K = "knowledge (general+manipur)"
COLS = ["T1 as written", "T1 reworded", "T1 mistyped", "T1 same, reworded", "T1 same, mistyped", "MayekQA know.", "MayekQA behav.", "para know.", "para behav.",
        "think know.", "think behav.", "read ok % (know.)", "names en→mni", "names mni→en", "sound exact", "sound chrF++",
        "write exact", "write chrF++", "glossary trained", "glossary held"]


def load(name):
    p = OUT / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


arms = sorted({p.stem.split("_", 1)[1] for p in OUT.glob("*_*.json") if p.stem.split("_", 1)[0] in ("t1", "names", "reading", "sound", "write", "glossary")}
              | {p.stem.rsplit("_scores_", 1)[1] for p in OUT.glob("*_scores_*.json")},
              key=lambda a: (a != "v4", a))
arms = [a for a in arms if a == "v4" or a.startswith("lora")]   # not glossary_split.json or glossary_test.json
print("| arm | " + " | ".join(COLS) + " |")
print("|---|" + "---:|" * len(COLS))
for a in arms:
    t1 = load(f"t1_{a}.json").get("summary", {})
    nm = load(f"names_{a}.json").get("summary", {})
    q = load(f"mayekqa_scores_{a}.json").get(a, {})
    p = load(f"mayekqa_para_scores_{a}.json").get(a, {})
    t = load(f"think_scores_{a}.json").get(f"{a}-think", {})
    rd = load(f"reading_{a}.json")
    sd = load(f"sound_{a}.json").get("summary", {})
    wr = load(f"write_{a}.json").get("summary", {})
    gl = load(f"glossary_{a}.json").get("summary", {})
    vals = [t1.get("chrf_ref_q"), t1.get("chrf_ref_rewrite"), t1.get("chrf_ref_slip"), t1.get("same_as_q_rewrite"),
            t1.get("same_as_q_slip"), q.get(K), q.get("behaviour"),
            p.get(K), p.get("behaviour"), t.get(K), t.get("behaviour"), rd.get("read_ok_pct_know"),
            nm.get("en2mni_exact"), nm.get("mni2en_exact"), sd.get("sound_exact"), sd.get("sound_chrf"),
            wr.get("write_exact"), wr.get("write_chrf"), gl.get("trained_pct"), gl.get("held_pct")]
    print(f"| {a} | " + " | ".join("" if v is None else str(v) for v in vals) + " |")
