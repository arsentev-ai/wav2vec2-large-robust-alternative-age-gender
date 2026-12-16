"""Independent test sets: VCTK (CC BY 4.0, exact age and gender) and LibriSpeech test-clean / test-other
(CC BY 4.0, gender), up to 20 clips per speaker, written as 16 kHz WAV to foreign/ with foreign/meta.jsonl.
"""
import io, os, json, random, tarfile, urllib.request, collections
import numpy as np, soundfile as sf, pyarrow.parquet as pq
from scipy.signal import resample_poly
from huggingface_hub import HfApi, hf_hub_download
random.seed(11); K = 20
os.makedirs("foreign", exist_ok=True); out = open("foreign/meta.jsonl", "w")
def save(name, x, sr, **kw):
    if x.ndim > 1: x = x.mean(1)
    if sr != 16000: x = resample_poly(x, 16000, sr)
    sf.write("foreign/" + name, x.astype(np.float32), 16000, subtype="PCM_16")
    out.write(json.dumps(dict(file=name, **kw)) + "\n")
# VCTK
files = [f for f in HfApi().list_repo_files("sanchit-gandhi/vctk", repo_type="dataset") if f.endswith(".parquet")]
cnt = collections.Counter()
for f in sorted(files):
    p = hf_hub_download("sanchit-gandhi/vctk", f, repo_type="dataset", local_dir="vctk_dl")
    rows = pq.read_table(p).to_pylist(); random.shuffle(rows)
    for r in rows:
        s = r["speaker_id"]
        if cnt[s] >= K or not r["age"] or r["gender"] not in ("F", "M"): continue
        x, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
        save(f"vctk_{s}_{cnt[s]}.wav", x, sr, set="vctk", spk=s, age=int(r["age"]), g=0 if r["gender"] == "F" else 1)
        cnt[s] += 1
    os.remove(p); print(f, len(cnt), flush=True)
# LibriSpeech
for part in ["test-clean", "test-other"]:
    tgz = f"{part}.tar.gz"
    urllib.request.urlretrieve(f"https://www.openslr.org/resources/12/{tgz}", tgz)
    gender, per = {}, collections.defaultdict(list)
    with tarfile.open(tgz) as t:
        names = [m for m in t.getmembers() if m.name.endswith(".flac")]
        for m in t.getmembers():
            if m.name.endswith("SPEAKERS.TXT"):
                for line in t.extractfile(m).read().decode().splitlines():
                    if line.startswith(";"): continue
                    c = [x.strip() for x in line.split("|")]
                    if len(c) > 2: gender[c[0]] = c[1]
        for m in names: per[m.name.split("/")[-3]].append(m)
        for s, ms in per.items():
            random.shuffle(ms)
            for j, m in enumerate(ms[:K]):
                x, sr = sf.read(io.BytesIO(t.extractfile(m).read()))
                save(f"libri_{part}_{s}_{j}.wav", x, sr, set="librispeech", spk=s, g=0 if gender[s] == "F" else 1)
    os.remove(tgz); print(part, len(per), flush=True)
out.close()
