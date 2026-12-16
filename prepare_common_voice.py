"""Common Voice 17.0 English (CC0): clips with age and gender labels, at most CAP (30) per speaker,
5% of training speakers held out as the exam split, the official test split kept for the final score.
Downloads the transcripts and the audio shards one at a time and keeps only the selected clips.
Output: clips/ and meta.jsonl (file, spk, age, g, split) in the current directory.
"""
import csv, random, json, os, tarfile, collections, sys
from huggingface_hub import hf_hub_download
csv.field_size_limit(10**9); random.seed(7)
R = "fsicoli/common_voice_17_0"; CAP = int(os.environ.get("CAP", 30))
for s in ("train", "test"):
    hf_hub_download(R, f"transcript/en/{s}.tsv", repo_type="dataset", local_dir="cv")
AGE = {"teens":16,"twenties":25,"thirties":35,"fourties":45,"fifties":55,"sixties":65,"seventies":75,"eighties":85,"nineties":95}
G = {"female_feminine":0, "male_masculine":1}
def lab(r): return r["age"] in AGE and r["gender"] in G
tr = [r for r in csv.DictReader(open("cv/transcript/en/train.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE) if lab(r)]
by = collections.defaultdict(list)
for r in tr: by[r["client_id"]].append(r)
spk = sorted(by); random.shuffle(spk)
exam_spk = set(spk[:len(spk)//20])
want = {}
for s in spk:
    rs = by[s]; random.shuffle(rs)
    for r in rs[:CAP]:
        want[r["path"]] = dict(spk=s[:12], age=AGE[r["age"]], g=G[r["gender"]], split="exam" if s in exam_spk else "train")
te = [r for r in csv.DictReader(open("cv/transcript/en/test.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE) if lab(r)]
for r in te: want[r["path"]] = dict(spk=r["client_id"][:12], age=AGE[r["age"]], g=G[r["gender"]], split="cvtest")
print("want", collections.Counter(v["split"] for v in want.values()), flush=True)
os.makedirs("clips", exist_ok=True)
got = {}
shards = [("train", i) for i in range(28)] + [("test", i) for i in range(3)]
for sp, i in shards:
    fn = f"audio/en/{sp}/en_{sp}_{i}.tar"
    try: p = hf_hub_download(R, fn, repo_type="dataset", local_dir="cv")
    except Exception as e: print("missing", fn, type(e).__name__, flush=True); continue
    with tarfile.open(p) as t:
        for m in t:
            b = os.path.basename(m.name)
            if b in want and b not in got:
                with open("clips/" + b, "wb") as o: o.write(t.extractfile(m).read())
                got[b] = want[b]
    os.remove(p)
    print(fn, "collected", len(got), flush=True)
with open("meta.jsonl", "w") as o:
    for b, v in got.items(): o.write(json.dumps(dict(file=b, **v)) + "\n")
print("total", collections.Counter(v["split"] for v in got.values()))
