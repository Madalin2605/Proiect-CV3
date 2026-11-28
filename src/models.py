"""Retelele pentru localizarea evenimentelor audio-vizuale (AVE), cele trei configuratii:

    audio_only  : Bi-LSTM peste features audio (VGGish)
    video_only  : Bi-LSTM peste features video (VGG19), mediate spatial
    av_att      : atentie vizuala ghidata de audio + doua Bi-LSTM + fuziune prin concatenare
                  (arhitectura AVE-Net / "A+V+att" din Tian et al., ECCV 2018)

Intrari (vezi src/data/dataset.py):
    audio : (B, 10, 128)          - un vector VGGish pentru fiecare secunda
    video : (B, 10, 7, 7, 512)    - harta VGG19 pool5 (7x7 regiuni, 512 canale) pe secunda
Iesire:
    logits : (B, 10, 29)          - scor pentru fiecare clasa (28 evenimente + fundal),
                                    pentru fiecare din cele 10 secunde

Encoderele (VGGish, VGG19) sunt preantrenate si inghetate: features sunt extrase o singura
data, offline. Aici se antreneaza doar partea temporala si clasificatorul.

Straturile pastreaza numele din `att_Net` (AVE-ECCV18). Spre deosebire de codul
original, `forward` intoarce logits (fara softmax); softmax-ul se aplica in functia de
cost sau la predictie.

Rolul fiecarui strat
--------------------
nn.LSTM(bidirectional=True)  `lstm_audio` / `lstm_video`
    Modeleaza contextul temporal: starea pentru secunda t depinde de secundele
    anterioare (directia inainte) si de cele urmatoare (directia inapoi). Iesirea pe
    fiecare secunda = concatenarea celor doua stari ascunse, 2 x 128 = 256 valori.
    Ajuta la localizare: un eveniment tine de obicei mai multe secunde consecutive.

nn.Linear `affine_audio` (128 -> 512), `affine_video` (512 -> 512)  [doar av_att]
    Proiecteaza audio si fiecare din cele 49 de regiuni video intr-un spatiu comun de
    dimensiune 512, urmat de ReLU, ca sa poata fi comparate.

nn.Linear `affine_v` (512 -> 49), `affine_g` (512 -> 49), `affine_h` (49 -> 1)  [doar av_att]
    Atentia aditiva (Bahdanau): pentru fiecare regiune r,
        scor_r = w_h^T * tanh(W_v * v_r + W_g * a)
    Scorurile trec prin softmax peste cele 49 de regiuni -> ponderi de atentie care
    spun unde in imagine este sursa sunetului. Vectorul vizual al secundei = media
    ponderata a regiunilor (bmm). Asa, audio "ghideaza" ce parte din cadru conteaza.

torch.cat (fuziune)  [doar av_att]
    Iesirile celor doua Bi-LSTM (256 audio + 256 video) se concateneaza -> 512 valori
    per secunda: fuziune la nivel de reprezentare (late fusion prin concatenare).

nn.ReLU + nn.Linear `L1` (in -> 64) + nn.ReLU + nn.Linear `L2` (64 -> 29)
    Clasificatorul aplicat independent fiecarei secunde: un MLP cu un strat ascuns de
    64 de neuroni. `L2` produce cele 29 de scoruri (logits).
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init

from src import config
from src.data.annotations import NUM_CLASSES

HIDDEN_DIM = 128        # dimensiunea starii ascunse a fiecarei directii LSTM
ATTENTION_DIM = 512     # spatiul comun audio-video pentru atentie
EMBEDDING_DIM = 64      # stratul ascuns al clasificatorului
VIDEO_DIM = config.VIDEO_SHAPE[-1]                       # 512 canale VGG19
NUM_REGIONS = config.VIDEO_SHAPE[0] * config.VIDEO_SHAPE[1]  # 7 x 7 = 49 regiuni


class SegmentClassifier(nn.Module):
    """Baza comuna: clasificatorul `L1` -> `L2`, aplicat fiecarei secunde."""

    modality = "av"  # ce features cere modelul: "audio" | "video" | "av"

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.relu = nn.ReLU()
        self.L1 = nn.Linear(input_dim, EMBEDDING_DIM)
        self.L2 = nn.Linear(EMBEDDING_DIM, NUM_CLASSES)

    def _init_classifier(self) -> None:
        init.xavier_uniform_(self.L1.weight)
        init.xavier_uniform_(self.L2.weight)

    def _classify(self, temporal: torch.Tensor) -> torch.Tensor:
        """(B, 10, input_dim) -> logits (B, 10, 29)."""
        return self.L2(self.relu(self.L1(self.relu(temporal))))

    @torch.no_grad()
    def predict_proba(self, audio: Optional[torch.Tensor], video: Optional[torch.Tensor]):
        return F.softmax(self(audio, video), dim=-1)


class AudioOnlyNet(SegmentClassifier):
    """audio (B, 10, 128) -> Bi-LSTM (B, 10, 256) -> MLP -> (B, 10, 29)."""

    modality = "audio"

    def __init__(self) -> None:
        super().__init__(HIDDEN_DIM * 2)
        self.lstm_audio = nn.LSTM(config.AUDIO_DIM, HIDDEN_DIM, 1,
                                  batch_first=True, bidirectional=True)
        self._init_classifier()

    def forward(self, audio: torch.Tensor, video: Optional[torch.Tensor] = None) -> torch.Tensor:
        temporal, _ = self.lstm_audio(audio)
        return self._classify(temporal)


class VideoOnlyNet(SegmentClassifier):
    """video (B, 10, 7, 7, 512) -> medie pe 49 regiuni (B, 10, 512) -> Bi-LSTM -> MLP."""

    modality = "video"

    def __init__(self) -> None:
        super().__init__(HIDDEN_DIM * 2)
        self.lstm_video = nn.LSTM(VIDEO_DIM, HIDDEN_DIM, 1,
                                  batch_first=True, bidirectional=True)
        self._init_classifier()

    def forward(self, audio: Optional[torch.Tensor], video: torch.Tensor) -> torch.Tensor:
        b, t = video.shape[:2]
        # Fara audio nu exista ghidaj pentru atentie -> media simpla a regiunilor.
        pooled = video.reshape(b, t, -1, VIDEO_DIM).mean(dim=2)
        temporal, _ = self.lstm_video(pooled)
        return self._classify(temporal)


class AVAttentionNet(SegmentClassifier):
    """A+V+att: atentie vizuala ghidata de audio, doua Bi-LSTM, fuziune prin concatenare."""

    modality = "av"

    def __init__(self) -> None:
        super().__init__(HIDDEN_DIM * 4)
        self.lstm_audio = nn.LSTM(config.AUDIO_DIM, HIDDEN_DIM, 1,
                                  batch_first=True, bidirectional=True)
        self.lstm_video = nn.LSTM(VIDEO_DIM, HIDDEN_DIM, 1,
                                  batch_first=True, bidirectional=True)
        self.affine_audio = nn.Linear(config.AUDIO_DIM, ATTENTION_DIM)
        self.affine_video = nn.Linear(VIDEO_DIM, ATTENTION_DIM)
        self.affine_v = nn.Linear(ATTENTION_DIM, NUM_REGIONS, bias=False)
        self.affine_g = nn.Linear(ATTENTION_DIM, NUM_REGIONS, bias=False)
        self.affine_h = nn.Linear(NUM_REGIONS, 1, bias=False)
        for layer in (self.affine_v, self.affine_g, self.affine_h, self.L1, self.L2,
                      self.affine_audio, self.affine_video):
            init.xavier_uniform_(layer.weight)

    def attention_weights(self, audio: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        """Ponderile de atentie peste regiuni, forma (B, 10, 49); suma pe regiuni = 1."""
        b, t = video.shape[:2]
        regions = video.reshape(b * t, -1, VIDEO_DIM)                        # (BT, 49, 512)
        v = self.relu(self.affine_video(regions))                            # (BT, 49, 512)
        a = self.relu(self.affine_audio(audio.reshape(b * t, -1)))           # (BT, 512)
        content = self.affine_v(v) + self.affine_g(a).unsqueeze(2)           # (BT, 49, 49)
        scores = self.affine_h(torch.tanh(content)).squeeze(2)               # (BT, 49)
        return F.softmax(scores, dim=-1).view(b, t, -1)

    def attend(self, audio: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        """Vectorul vizual al fiecarei secunde, ponderat de atentie: (B, 10, 512)."""
        b, t = video.shape[:2]
        regions = video.reshape(b * t, -1, VIDEO_DIM)
        weights = self.attention_weights(audio, video).reshape(b * t, 1, -1)  # (BT, 1, 49)
        return torch.bmm(weights, regions).view(b, t, VIDEO_DIM)

    def forward(self, audio: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        attended = self.attend(audio, video)
        temporal_audio, _ = self.lstm_audio(audio)        # (B, 10, 256)
        temporal_video, _ = self.lstm_video(attended)     # (B, 10, 256)
        fused = torch.cat((temporal_audio, temporal_video), dim=-1)  # (B, 10, 512)
        return self._classify(fused)


MODELS = {
    "audio_only": AudioOnlyNet,
    "video_only": VideoOnlyNet,
    "av_att": AVAttentionNet,
}

DISPLAY_NAMES = {
    "audio_only": "Audio only",
    "video_only": "Video only",
    "av_att": "A+V+att",
}


def build_model(name: str) -> SegmentClassifier:
    """Creeaza reteaua pentru configuratia `name` (audio_only | video_only | av_att)."""
    if name not in MODELS:
        raise ValueError(f"model necunoscut {name!r}; alege din {list(MODELS)}")
    return MODELS[name]()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
