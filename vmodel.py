"""Model class and audio helpers used by train.py and evaluate.py.

Same architecture as audeering/wav2vec2-large-robust-24-ft-age-gender (drop-in):
age = 1 value (years / 100), gender = probabilities for [female, male, child].
"""
import torch, torch.nn as nn, numpy as np, soundfile as sf
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel
class ModelHead(nn.Module):
    def __init__(s, c, n):
        super().__init__(); s.dense = nn.Linear(c.hidden_size, c.hidden_size); s.dropout = nn.Dropout(c.final_dropout); s.out_proj = nn.Linear(c.hidden_size, n)
    def forward(s, x): return s.out_proj(s.dropout(torch.tanh(s.dense(s.dropout(x)))))
class AgeGenderModel(Wav2Vec2PreTrainedModel):
    def __init__(s, c):
        super().__init__(c); s.config = c; s.wav2vec2 = Wav2Vec2Model(c); s.age = ModelHead(c, 1); s.gender = ModelHead(c, 3); s.post_init()
    def forward(s, input_values, raw=False):
        h = s.wav2vec2(input_values)[0].mean(1)
        a, g = s.age(h), s.gender(h)
        return (h, a, g) if raw else (h, a, torch.softmax(g, 1))
def load(path, maxs=10.0):
    x, sr = sf.read(path, dtype="float32", always_2d=True); x = x.mean(1)
    if sr != 16000:
        from scipy.signal import resample_poly; x = resample_poly(x, 16000, sr).astype(np.float32)
    return x[: int(maxs * 16000)]
def norm(x): return (x - x.mean()) / np.sqrt(x.var() + 1e-7)
