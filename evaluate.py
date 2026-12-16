"""Score age and gender models on prepared test clips.

Usage: python evaluate.py <meta.jsonl> <audio dir> <set1,set2,...> <model1> [<model2> ...]

  python evaluate.py meta.jsonl clips cvtest arsentev-ai/wav2vec2-large-robust-alternative-age-gender
  python evaluate.py foreign/meta.jsonl foreign vctk,librispeech \
      arsentev-ai/wav2vec2-large-robust-alternative-age-gender audeering/wav2vec2-large-robust-24-ft-age-gender

meta.jsonl comes from prepare_common_voice.py (sets: cvtest, exam) or prepare_eval_sets.py (sets: vctk, librispeech).
Per set: gender accuracy and balanced accuracy (UAR) for female vs male, age MAE in years where ages are known,
and decade accuracy on Common Voice. Every model gets the same clips: mono, 16 kHz, first 10 seconds, normalised.
Results are printed and written to results-local.json.
"""
import json
import sys
import time

import numpy as np
import torch

from vmodel import AgeGenderModel, load, norm

meta, adir, sets = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
rows = [json.loads(line) for line in open(meta)]
dev = "cuda" if torch.cuda.is_available() else "cpu"
res = {}
for mid in sys.argv[4:]:
    m = AgeGenderModel.from_pretrained(mid).to(dev).eval()
    res[mid] = {}
    for st in sets:
        R = [r for r in rows if r.get("set", r.get("split")) == st]
        t0 = time.time()
        pa, pg = [], []
        with torch.no_grad():
            for r in R:
                x = torch.from_numpy(norm(load(f"{adir}/{r['file']}")))[None].to(dev)
                _, a, g = m(x)
                pa.append(a.item() * 100)
                pg.append(int(g[0, :2].argmax()))  # female vs male; child is ignored (no children in the test sets)
        G = np.array([r["g"] for r in R])
        P = np.array(pg)
        uar = np.mean([(P[G == c] == c).mean() for c in (0, 1) if (G == c).any()])
        o = dict(n=len(R), g_acc=round(float((P == G).mean()), 4), g_uar=round(float(uar), 4), sec=round(time.time() - t0, 1))
        if "age" in R[0]:
            A = np.array([r["age"] for r in R])
            PA = np.array(pa)
            o["age_mae"] = round(float(np.abs(PA - A).mean()), 2)
            if st in ("cvtest", "exam"):
                o["decade_acc"] = round(float((np.clip(np.floor(PA / 10), 1, 9) == np.floor(A / 10)).mean()), 4)
        res[mid][st] = o
        print(mid, st, o, flush=True)
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()
json.dump(res, open("results-local.json", "w"), indent=1)
