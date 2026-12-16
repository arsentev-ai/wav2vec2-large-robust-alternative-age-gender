<p align="center">
  <img alt="Voice Age and Gender by Evgenii Arsentev: open Apache-2.0 alternative to wav2vec2-large-robust-24-ft-age-gender" src="assets/banner.png" width="100%">
</p>

# wav2vec2-large-robust-alternative-age-gender: Open Apache-2.0 Age and Gender Recognition from Speech

**An open alternative to audeering's wav2vec2-large-robust-24-ft-age-gender that you can use in commercial products: it predicts a speaker's age and gender from English speech, by Evgenii Arsentev.** Same architecture and the same outputs as [audeering/wav2vec2-large-robust-24-ft-age-gender](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender), so it is a drop-in replacement, but it is licensed under Apache-2.0, while the original's CC BY-NC-SA 4.0 license does not allow commercial use. Gender accuracy is ahead of or on par with both audeering models on all three test sets; age error is about half on Common Voice and higher on VCTK.

<p align="center">
  <a href="https://huggingface.co/arsentev-ai/wav2vec2-large-robust-alternative-age-gender"><img alt="Hugging Face model" src="https://img.shields.io/badge/%F0%9F%A4%97%20model-wav2vec2--large--robust--alternative--age--gender-ffcc4d"></a>
  <a href="https://github.com/arsentev-ai/wav2vec2-large-robust-alternative-age-gender"><img alt="GitHub code and evaluation" src="https://img.shields.io/badge/GitHub-code%20%26%20evaluation-24292f?logo=github"></a>
  <a href="CHANGELOG.md"><img alt="Version 1.0.0" src="https://img.shields.io/badge/version-1.0.0-59636e"></a>
  <a href="https://doi.org/10.5281/zenodo.DOI_PLACEHOLDER"><img alt="DOI 10.5281/zenodo.DOI_PLACEHOLDER" src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.DOI__PLACEHOLDER-2a78d6"></a>
  <img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-2a78d6">
  <img alt="Commercial use allowed" src="https://img.shields.io/badge/commercial%20use-allowed-1baf7a">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab?logo=python&logoColor=white">
  <img alt="Gender accuracy 0.965 on Common Voice 17 EN test" src="https://img.shields.io/badge/gender%20acc%20(CV17%20EN)-0.965-59636e">
  <img alt="317M parameters" src="https://img.shields.io/badge/parameters-317M-59636e">
  <img alt="Weights: safetensors" src="https://img.shields.io/badge/weights-safetensors-59636e">
  <img alt="transformers 5.27.1, torch 2.15.0" src="https://img.shields.io/badge/tested%20with-transformers%205.27.1%20%7C%20torch%202.15.0-59636e">
</p>

## TL;DR

- **What:** speaker age and gender from a voice recording. Input: raw English speech at 16 kHz. Output: age (0 to 1, multiply by 100 for years) and probabilities for female, male and child, plus the pooled 1024-dimensional embedding.
- **License:** **Apache-2.0**, commercial use allowed. Both audeering models (24-layer and 6-layer) are CC BY-NC-SA 4.0 (non-commercial).
- **Drop-in:** the same `AgeGenderModel` / `ModelHead` code and output order as audeering's model card; change the model name and nothing else.
- **Gender:** accuracy **0.965** on Common Voice 17 EN test (audeering 24-layer 0.917, 6-layer 0.933), 0.991 on VCTK (0.989 / 0.995), **0.953** on LibriSpeech (0.943 / 0.946).
- **Age:** mean error **6.3 years** on Common Voice (audeering 11.3 / 10.3), but **6.6 years on VCTK, where audeering is better (4.7)**.
- **Model:** fine-tuned from [facebook/wav2vec2-large-robust](https://huggingface.co/facebook/wav2vec2-large-robust) (Apache-2.0) on Common Voice 17 English (CC0).

## At a glance

| | |
|---|---|
| Task | Speaker age regression and gender classification (female / male / child) from speech |
| Language | English |
| Input | Raw waveform, mono, 16 kHz |
| Output | `[age, female, male, child]`: age in [0, 1] (× 100 = years), three softmax probabilities; optional pooled embedding (1024) |
| Architecture | wav2vec2-large-robust, 24 transformer layers, mean pooling, two heads (as in audeering's model) |
| Parameters | 317M |
| Weights | `model.safetensors`, float32, 1.27 GB |
| Gender accuracy | Common Voice 17 EN test **0.965** · VCTK 0.991 · LibriSpeech **0.953** |
| Age MAE, years | Common Voice 17 EN test **6.3** · VCTK 6.6 (audeering 4.7) |
| License | Apache-2.0 (base model Apache-2.0, training data CC0, see [NOTICE](NOTICE)) |
| Commercial use | yes |
| Author | Evgenii Arsentev ([ORCID 0000-0002-9120-7298](https://orcid.org/0000-0002-9120-7298)) |

## Results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/chart-results-dark.svg">
    <img alt="Gender accuracy: this model 0.965 on Common Voice 17 EN test, 0.991 on VCTK, 0.953 on LibriSpeech; audeering 24-layer 0.917, 0.989, 0.943; audeering 6-layer 0.933, 0.995, 0.946. Age MAE in years: this model 6.3 on Common Voice and 6.6 on VCTK; audeering 24-layer 11.3 and 4.7; audeering 6-layer 10.3 and 4.7." src="assets/chart-results-light.svg" width="100%">
  </picture>
</p>

Gender: accuracy (higher is better). Age: mean absolute error in years (lower is better).

| Test set | This model (Apache-2.0) | [audeering 24-layer](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender) (CC BY-NC-SA 4.0) | [audeering 6-layer](https://huggingface.co/audeering/wav2vec2-large-robust-6-ft-age-gender) (CC BY-NC-SA 4.0) |
|---|---|---|---|
| Common Voice 17 EN test, gender / age | **.965 / 6.3** | .917 / 11.3 | .933 / 10.3 |
| VCTK, gender / age | .991 / 6.6 | .989 / **4.7** | **.995 / 4.7** |
| LibriSpeech, gender only | **.953** | .943 | .946 |

**Where it loses: age on VCTK.** On VCTK both audeering models estimate age better (4.7 years of error against 6.6). Gender on VCTK is on par (0.991 against 0.989 and 0.995). Read the [Limitations](#limitations) before choosing.

**Why the Common Voice gap is large:** this model was trained on Common Voice 17 English (train split, test speakers never seen), so Common Voice is its home ground; VCTK and LibriSpeech are independent sets for both models. Common Voice also labels age by decade, which is the same scale this model learned.

### Evaluation protocol

- **Common Voice 17 EN test:** 2,463 test clips with gender and age labels; age is a decade, scored as its midpoint (teens 16, twenties 25, thirties 35, ...). No test speaker appears in training.
- **VCTK:** 2,180 clips, up to 20 per speaker, exact age and gender of each speaker.
- **LibriSpeech** test-clean and test-other: 1,460 clips, up to 20 per speaker, gender only.
- **Gender metric:** accuracy of female vs male (argmax over the first two probabilities; `child` is ignored because no test set has children). **Age metric:** mean absolute error of `age × 100` in years.
- **Same conditions for every model:** same script ([`evaluate.py`](evaluate.py)), same clips, mono 16 kHz, first 10 seconds of each clip. All numbers, including balanced gender accuracy (UAR) and decade accuracy, are in [`results.json`](results.json).

## Example output

Real output of [`examples/quickstart.py`](examples/quickstart.py) on five VCTK recordings (one sentence each, 3 to 5 seconds); file names shortened and the true labels added on the right:

```
vctk_p225.wav: age 36 years, female (female 0.997, male 0.003, child 0.000)    true: female, 23
vctk_p226.wav: age 26 years, male (female 0.000, male 1.000, child 0.000)      true: male, 22
vctk_p227.wav: age 32 years, male (female 0.000, male 1.000, child 0.000)      true: male, 38
vctk_p228.wav: age 24 years, female (female 0.999, male 0.001, child 0.000)    true: female, 22
vctk_p229.wav: age 31 years, female (female 1.000, male 0.000, child 0.000)    true: female, 23
```

Gender is right on all five; age is off by 2 to 13 years, in line with the 6.6-year average error on VCTK. Treat the age as a rough estimate, not a measurement.

## Quick start

```
pip install -r requirements.txt    # torch, transformers, soundfile, scipy (tested versions pinned)
python examples/quickstart.py speech.wav
```

The code below is the same as in audeering's model card, with the model name changed:

```python
import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2FeatureExtractor
from transformers.models.wav2vec2.modeling_wav2vec2 import Wav2Vec2Model, Wav2Vec2PreTrainedModel


class ModelHead(nn.Module):
    r"""Classification head."""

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
    r"""Age and gender from speech."""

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


# load model from hub
device = "cpu"
model_name = "arsentev-ai/wav2vec2-large-robust-alternative-age-gender"
processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
model = AgeGenderModel.from_pretrained(model_name).to(device).eval()

# dummy signal: replace with your mono 16 kHz speech as float32
sampling_rate = 16000
signal = np.zeros((1, sampling_rate), dtype=np.float32)


def process_func(x: np.ndarray, sampling_rate: int, embeddings: bool = False) -> np.ndarray:
    r"""Predict age and gender or extract embeddings from raw audio signal."""
    y = processor(x, sampling_rate=sampling_rate)["input_values"][0]
    y = torch.from_numpy(y.reshape(1, -1)).to(device)
    with torch.no_grad():
        y = model(y)
        y = y[0] if embeddings else torch.hstack([y[1], y[2]])
    return y.detach().cpu().numpy()


print(process_func(signal, sampling_rate))
#    Age        female     male       child
# [[0.27316332 0.15975979 0.8402393  0.00000092]]   (silence: meaningless, only shows the format)

print(process_func(signal, sampling_rate, embeddings=True))
# pooled hidden states of the last transformer layer, shape (1, 1024)
```

Age in years is `output[0][0] * 100`; gender is the larger of `female` and `male`. Audio at another sampling rate must be resampled to 16 kHz first ([`examples/quickstart.py`](examples/quickstart.py) does it for any file `soundfile` can read). Coming from audeering's model: `Wav2Vec2Processor` there and `Wav2Vec2FeatureExtractor` here do the same normalisation; this repository ships no tokenizer because none is needed.

## Use it for / do not use it for

| Use it for | Do not use it for |
|---|---|
| Commercial products where a CC BY-NC-SA model is not allowed | Children's voices: there were no children in the training data (see Limitations) |
| Gender of English speakers in call analytics, voice apps, dataset annotation and balancing | Non-English speech: trained and tested on English only |
| Rough age bands (20s, 30s, 50s+) for analytics and dataset statistics | Precise age, age verification or any decision about a single person's legal age |
| A speaker embedding for your own downstream classifier (`embeddings=True`) | Identifying people, or inferring anything sensitive beyond what a listener hears |

## Limitations

- **Age on VCTK is worse than audeering:** 6.6 years of mean error against 4.7 for both audeering models. Do not read the Common Voice result as "better at age everywhere".
- **Common Voice is this model's own dataset:** it was trained on Common Voice 17 EN train; the test split was held out by speaker. VCTK and LibriSpeech are independent for both models.
- **Coarse age labels:** Common Voice gives age by decade, and training used the decade midpoint, so the model knows exact age more coarsely than a model trained on exact ages.
- **No children:** the training data has no child speakers. The `child` output is kept only for compatibility with audeering's output format; it was never trained and should be ignored.
- **English only.**
- Gender here means the binary female / male label that speakers chose in Common Voice and that VCTK and LibriSpeech list; the model predicts how a voice sounds, not a person's identity.

## Reproduce

Evaluation and training code is in this repository; the data comes from public datasets on Hugging Face and OpenSLR.

```
pip install -r requirements-train.txt
python prepare_common_voice.py    # training data: Common Voice 17 EN
python prepare_eval_sets.py       # test data: VCTK, LibriSpeech
python train.py facebook/wav2vec2-large-robust runs/v1 10
python evaluate.py meta.jsonl clips cvtest runs/v1/best
python evaluate.py foreign/meta.jsonl foreign vctk,librispeech runs/v1/best \
    audeering/wav2vec2-large-robust-24-ft-age-gender \
    audeering/wav2vec2-large-robust-6-ft-age-gender
```

- **Data:** Common Voice 17.0 English (CC0), clips with both an age and a gender label; VCTK and LibriSpeech test clips, up to 20 per speaker, for evaluation only; about 13,000 Common Voice speakers, at most 30 clips per speaker, 179,000 training clips. 5% of the speakers form a held-out exam split; the Common Voice test split is used only for the final score.
- **Training:** 4-second random crops, gender cross-entropy (class-balanced) plus 2 × L1 loss on age / 100, AdamW, learning rate 3e-5 for the encoder and 20 times higher for the heads, 60,000 clips per round. After each round the exam split decides whether the model improved (gender UAR minus age MAE / 25); training stops after two rounds without gain. The best round was round 4: exam gender UAR 0.957, age MAE 5.7 years.
- **Rounds:** `train.py` gets at most 10 rounds (this also sets the learning-rate schedule); early stopping ended the release run after round 6.
- **Final scores** were computed once, after training, on the three test sets above.
- On Python 3.14, PyTorch's `DataLoader` needs `multiprocessing_context="fork"` (already set in `train.py`).
- A GPU is needed for training (each round took about 20 minutes on one GPU). Other GPUs and library versions can change the last digit of the results.

## Data and licenses

| Component | Source | License | Used for |
|---|---|---|---|
| Base model | [facebook/wav2vec2-large-robust](https://huggingface.co/facebook/wav2vec2-large-robust) | Apache-2.0 | starting weights |
| Training data | [Common Voice 17.0](https://huggingface.co/datasets/fsicoli/common_voice_17_0), English | CC0 1.0 | training and held-out exam |
| Test sets | Common Voice 17.0 EN test, [VCTK](https://datashare.ed.ac.uk/handle/10283/3443), [LibriSpeech](https://www.openslr.org/12) | CC0 / CC BY 4.0 / CC BY 4.0 | evaluation only |
| This model | weights, code, model card | **Apache-2.0** | you |

**Not used:** audeering's models or their outputs (neither as a teacher nor for labels), and no non-commercial data.

## Files

- [`examples/quickstart.py`](examples/quickstart.py): age and gender for your audio files (CPU or GPU).
- [`vmodel.py`](vmodel.py): the model class and audio loading used by the scripts.
- [`evaluate.py`](evaluate.py), [`prepare_eval_sets.py`](prepare_eval_sets.py): evaluation for this model and the audeering models.
- [`prepare_common_voice.py`](prepare_common_voice.py), [`train.py`](train.py): training data and training.
- [`results.json`](results.json): all numbers from this page.
- [`requirements.txt`](requirements.txt) (inference), [`requirements-train.txt`](requirements-train.txt) (data, training, evaluation).
- [`CHANGELOG.md`](CHANGELOG.md), [`CITATION.cff`](CITATION.cff), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md).

## Support and contributing

- **Wrong prediction or a bug?** [Open a bug report](https://github.com/arsentev-ai/wav2vec2-large-robust-alternative-age-gender/issues/new?template=bug_report.yml).
- **Tested it on your own data?** Share the numbers, matching or not, with the [independent result](https://github.com/arsentev-ai/wav2vec2-large-robust-alternative-age-gender/issues/new?template=reproduction.yml) template.
- **Vulnerability?** Report privately, see [`SECURITY.md`](SECURITY.md). Pull requests: see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The base model [facebook/wav2vec2-large-robust](https://huggingface.co/facebook/wav2vec2-large-robust) is Apache-2.0; the training data, Common Voice, is CC0. This model is independent and is not affiliated with or endorsed by audeering; "audeering/wav2vec2-large-robust-24-ft-age-gender" is named only to describe what this model can replace.

## Citation

```bibtex
@software{arsentev_2026_wav2vec2_large_robust_alternative_age_gender,
  author  = {Arsentev, Evgenii},
  title   = {Voice Age and Gender: an open Apache-2.0 wav2vec2-large-robust age-gender alternative},
  year    = {2026},
  version = {1.0.0},
  doi     = {10.5281/zenodo.DOI_PLACEHOLDER},
  url     = {https://huggingface.co/arsentev-ai/wav2vec2-large-robust-alternative-age-gender}
}
```

## Author

Evgenii Arsentev ([ORCID 0000-0002-9120-7298](https://orcid.org/0000-0002-9120-7298)), researcher and developer of open-source AI tools. More models: [huggingface.co/arsentev-ai](https://huggingface.co/arsentev-ai) · code: [github.com/arsentev-ai](https://github.com/arsentev-ai) · [arsentev.ai](https://arsentev.ai)
