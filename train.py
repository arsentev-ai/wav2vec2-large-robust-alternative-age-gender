"""Fine-tune wav2vec2-large-robust for age and gender.

Usage: python train.py <base model> <output dir> <max rounds>
       python train.py facebook/wav2vec2-large-robust runs/v1 10
Data: meta.jsonl + clips/ from prepare_common_voice.py.
Training runs in rounds; after each round a held-out exam split (5% of speakers) is scored,
the best round is saved to <output dir>/best, and training stops after 2 rounds without gain.
Environment overrides: N (clips per round), BS, CROP (seconds), LR, LAM (age loss weight), NEX (exam clips).
"""
import sys, os, json, random, time, numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from vmodel import AgeGenderModel, load, norm
BASE, OUT, WAVES = sys.argv[1], sys.argv[2], int(sys.argv[3])
N = int(os.environ.get("N", 60000)); BS = int(os.environ.get("BS", 16)); CROP = float(os.environ.get("CROP", 4.0))
LR = float(os.environ.get("LR", 3e-5)); LAM = float(os.environ.get("LAM", 2.0)); NEX = int(os.environ.get("NEX", 3000))
random.seed(0); torch.manual_seed(0)
rows = [json.loads(l) for l in open("meta.jsonl")]
tr = [r for r in rows if r["split"] == "train"]; ex = [r for r in rows if r["split"] == "exam"]
random.shuffle(ex); ex = ex[:NEX]
print("train", len(tr), "exam", len(ex), "LR", LR, "N", N, flush=True)
class DS(Dataset):
    def __init__(s, R, crop): s.R, s.crop = R, crop
    def __len__(s): return len(s.R)
    def __getitem__(s, i):
        r = s.R[i]
        try: x = load("clips/" + r["file"], 30)
        except Exception: x = np.zeros(16000, np.float32)
        L = int(s.crop * 16000)
        if len(x) > L: j = random.randint(0, len(x) - L); x = x[j:j + L]
        x = norm(x)
        if len(x) < L: x = np.pad(x, (0, L - len(x)))
        return torch.from_numpy(x.astype(np.float32)), torch.tensor(r["age"] / 100, dtype=torch.float32), torch.tensor(r["g"])
m = AgeGenderModel.from_pretrained(BASE)
m.wav2vec2.feature_extractor._freeze_parameters()
m.config.layerdrop = 0.0
m.cuda()  # a CUDA GPU is required for training
head = [p for n, p in m.named_parameters() if not n.startswith("wav2vec2")]
body = [p for n, p in m.named_parameters() if n.startswith("wav2vec2") and p.requires_grad]
opt = torch.optim.AdamW([{"params": body, "lr": LR}, {"params": head, "lr": LR * 20}], weight_decay=0.01)
steps = WAVES * (N // BS); warm = int(0.05 * steps)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * max(0.05, 1 - s / steps))
nf = sum(r["g"] == 0 for r in tr) / len(tr); cw = torch.tensor([0.5 / nf, 0.5 / (1 - nf), 1.0]).cuda()
def exam():
    m.eval(); pa, pg = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for r in ex:
            x = torch.from_numpy(norm(load("clips/" + r["file"], 10)))[None].cuda()
            _, a, g = m(x); pa.append(a.float().item() * 100); pg.append(int(g[0, :2].argmax()))
    m.train()
    G = np.array([r["g"] for r in ex]); P = np.array(pg); A = np.array([r["age"] for r in ex])
    uar = float(np.mean([(P[G == c] == c).mean() for c in (0, 1)])); mae = float(np.abs(np.array(pa) - A).mean())
    return uar - mae / 25, uar, mae   # one number: gender UAR minus age MAE/25 years
best, bad = exam()[0], 0; print("round 0", round(best, 4), flush=True); best = -9
for w in range(1, WAVES + 1):
    t0 = time.time(); samp = random.sample(tr, min(N, len(tr)))
    dl = DataLoader(DS(samp, CROP), batch_size=BS, shuffle=True, num_workers=12, drop_last=True, multiprocessing_context="fork")
    tot = 0
    for i, (x, a, g) in enumerate(dl):
        x, a, g = x.cuda(), a.cuda(), g.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, pa, pg = m(x, raw=True)
        loss = F.cross_entropy(pg.float(), g, weight=cw) + LAM * F.l1_loss(pa.float().squeeze(1), a)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
        tot += loss.item()
    s, uar, mae = exam()
    print(f"round {w} score {s:.4f} UAR {uar:.4f} MAE {mae:.2f} loss {tot / (i + 1):.4f} {time.time() - t0:.0f}s", flush=True)
    if s > best:
        best, bad = s, 0; m.save_pretrained(OUT + "/best"); print("  best round", w, flush=True)
    else:
        bad += 1
        if bad >= 2: print("stop: 2 rounds without gain", flush=True); break
