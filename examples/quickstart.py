"""Age and gender from a voice recording with the open Apache-2.0 model by Evgenii Arsentev.

    pip install -r requirements.txt
    python examples/quickstart.py speech1.wav speech2.flac ...

Without arguments it runs on one second of silence, only to show that everything loads.
Runs on CPU or on a CUDA GPU, picked automatically. Any sampling rate is accepted; audio is resampled to 16 kHz.
"""
import os
import sys

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from scipy.signal import resample_poly
from transformers import Wav2Vec2FeatureExtractor
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel

MODEL = os.environ.get("MODEL", "arsentev-ai/wav2vec2-large-robust-alternative-age-gender")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16000


class ModelHead(nn.Module):
    """Classification / regression head (same layout as audeering/wav2vec2-large-robust-24-ft-age-gender)."""

    def __init__(self, config, num_labels):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, num_labels)

    def forward(self, features, **kwargs):
        x = self.dropout(features)
        x = torch.tanh(self.dense(x))
        x = self.dropout(x)
        return self.out_proj(x)


class AgeGenderModel(Wav2Vec2PreTrainedModel):
    """Age (1 value, years / 100) and gender (probabilities for female, male, child)."""

    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.wav2vec2 = Wav2Vec2Model(config)
        self.age = ModelHead(config, 1)
        self.gender = ModelHead(config, 3)
        self.post_init()

    def forward(self, input_values):
        hidden_states = self.wav2vec2(input_values)[0].mean(dim=1)
        logits_age = self.age(hidden_states)
        logits_gender = torch.softmax(self.gender(hidden_states), dim=1)
        return hidden_states, logits_age, logits_gender


processor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL)
model = AgeGenderModel.from_pretrained(MODEL).to(DEVICE).eval()


def read_audio(path, max_seconds=30):
    """Mono float32 at 16 kHz."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR:
        x = resample_poly(x, SR, sr).astype(np.float32)
    return x[: max_seconds * SR]


def process_func(x: np.ndarray, sampling_rate: int = SR, embeddings: bool = False) -> np.ndarray:
    """[[age, female, male, child]] for a 16 kHz signal, or the pooled embedding (1, 1024)."""
    y = processor(x, sampling_rate=sampling_rate)["input_values"][0].reshape(1, -1)
    y = torch.from_numpy(y).to(DEVICE)
    with torch.no_grad():
        out = model(y)
    y = out[0] if embeddings else torch.hstack([out[1], out[2]])
    return y.detach().cpu().numpy()


if __name__ == "__main__":
    files = sys.argv[1:]
    if not files:
        print(process_func(np.zeros(SR, dtype=np.float32)))
        print("(silence; pass speech files as arguments for real predictions)")
    for f in files:
        age, female, male, child = process_func(read_audio(f))[0]
        gender = "female" if female >= male else "male"
        print(f"{os.path.basename(f)}: age {age * 100:.0f} years, {gender} "
              f"(female {female:.3f}, male {male:.3f}, child {child:.3f})")
