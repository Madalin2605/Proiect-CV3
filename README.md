# Localizarea si clasificarea evenimentelor audio-vizuale prin compararea modalitatilor audio, video si audio-video

Fiecare segment de 1 secunda dintr-un videoclip AVE este clasificat intr-una din
28 de clase de eveniment sau in clasa *fundal* (29 de clase in total). Se compara
trei configuratii: **doar audio**, **doar video** si **audio + video**.

## Structura

```
data/
  AVE_Dataset/          Annotations.txt, train/val/testSet.txt (adnotarile AVE)
  splits/               train.txt, val.txt, test.txt - indicii clipurilor pe split
  features/             audio_feature.h5, visual_feature.h5   (nu sunt pe git)
src/
  config.py             cai si constante
  data/
    annotations.py      citirea adnotarilor, clase, etichete per segment, split-uri
    transforms.py       transformari pe features (pooling, normalizare, augmentare)
    dataset.py          AVEDataset (torch Dataset) + build_dataloaders
  preprocessing/
    extract_features.py videoclip -> features VGG19 (video) si VGGish (audio)
  models.py             cele 3 retele (audio_only, video_only, av_att) + build_model
  engine.py             functia de cost, o epoca de antrenare, evaluarea, seed-ul
  checkpoint.py         salvarea/incarcarea progresului (model, optimizator, scheduler, RNG)
  plotting.py           graficele: curbe train/val/test, comparatii, matrice de confuzie
  train.py              antrenarea (cu checkpoint complet si --resume)
  evaluate.py           testarea pe split-ul de test
scripts/
  make_splits.py        genereaza data/splits/*.txt
  check_data.py         verifica Dataset-ul si DataLoader-ele
  model_summary.py      creeaza modelele si afiseaza straturile, formele si parametrii
runs/
  <experiment>/         baseline = fara augmentare
    <configuratie>/seed_<seed>/   rezultatele unei antrenari (vezi "Rezultate")
    comparison_*.png, test_accuracy.png
```

## Date

Setul de date **AVE** (Tian et al., ECCV 2018): 4143 de clipuri de 10 s, 28 de
categorii de evenimente, adnotate temporal (inceputul si sfarsitul evenimentului).

### Split train / val / test

Se foloseste split-ul oficial AVE, ca rezultatele sa fie comparabile cu literatura:

| split | clipuri | proportie | segmente de 1 s |
|-------|--------:|----------:|----------------:|
| train | 3339    | ~80%      | 33390           |
| val   | 402     | ~10%      | 4020            |
| test  | 402     | ~10%      | 4020            |

Split-urile nu se suprapun. Fisierele `data/splits/*.txt` contin indicii
randurilor din `Annotations.txt` si se pot regenera cu `python -m scripts.make_splits`.

### Pre-procesare

1. **Offline**: `src/preprocessing/extract_features.py` extrage features cu encodere
   preantrenate si inghetate:
   - **video**: 16 cadre/s -> resize 224x224 + normalizare ImageNet -> VGG19 (pool5)
     -> medie pe secunda -> `(10, 7, 7, 512)`
   - **audio**: mono 16 kHz -> spectrograma log-mel 96x64 pe secunda -> VGGish -> `(10, 128)`
2. **La incarcare** (`src/data/transforms.py`):
   - `SpatialAvgPool`: `(10, 7, 7, 512) -> (10, 512)` (optional, pentru clasificatoare compacte)
   - `Standardize`: normalizare per canal, cu medie/abatere calculate **doar pe train**
   - `GaussianNoise`, `FeatureDropout`: augmentari aplicate **doar pe train**
3. **Etichete**: construite din `Annotations.txt`; secundele `[start, end)` primesc clasa
   evenimentului, restul primesc clasa 28 (fundal).

### Obtinerea features

Fisierele `.h5` (~8 GB pentru video) nu sunt incluse in repository. Acestea fie sunt extrase
cu scriptul de mai sus (src/preprocessing/extract_features.py, cu videoclipurile in `data/AVE_Dataset/AVE/`), fie sunt folosite
features-urile publicate de autorii AVE
([github.com/YapengTian/AVE-ECCV18](https://github.com/YapengTian/AVE-ECCV18)).
Pentru a nu fii copiate, caile catre ele se pun in fisierul local
`local_paths.json` (nu e pus pe git), pornind de la `local_paths.example.json`:

```json
{
  "audio_h5": "cale/catre/audio_feature.h5",
  "video_h5": "cale/catre/visual_feature.h5"
}
```

Alternativ: variabilele de mediu `AVE_AUDIO_H5` / `AVE_VIDEO_H5`, sau fisierele
puse direct in `data/features/`.

## Utilizare

### Mediu virtual (`.venv`)

Testat cu Python 3.12 pe Windows, GPU NVIDIA (CUDA 12.1).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1            # Git Bash: source .venv/Scripts/activate
python -m pip install --upgrade pip
# PyTorch cu suport CUDA 12.1 (pentru CPU: scoate --index-url)
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### Rulare

```bash
python -m scripts.check_data          # verifica split-urile si DataLoader-ele
```

```python
from src.data import build_dataloaders

loaders = build_dataloaders(modality="av", batch_size=64)   # "audio" | "video" | "av"
for batch in loaders["train"]:
    audio, video, label = batch["audio"], batch["video"], batch["label"]
    # audio (B, 10, 128), video (B, 10, 7, 7, 512), label (B, 10) cu valori 0..28
```

Pentru resurse limitate: `video_pool=True` (video devine `(B, 10, 512)`) si/sau
`subset_fraction=0.3` (antrenare pe 30% din train).

## Modelul

Trei configuratii, toate cu iesirea `(B, 10, 29)` (clasa fiecarei secunde):

| configuratie | intrare | arhitectura | parametri |
|--------------|---------|-------------|----------:|
| `audio_only` | audio `(B,10,128)` | Bi-LSTM(128) -> MLP 256-64-29 | 282.525 |
| `video_only` | video `(B,10,7,7,512)` | medie pe 7x7 regiuni -> Bi-LSTM(128) -> MLP 256-64-29 | 675.741 |
| `av_att` | audio + video | atentie vizuala ghidata de audio -> 2 x Bi-LSTM -> concatenare -> MLP 512-64-29 | 1.335.246 |

`av_att` este arhitectura AVE-Net / A+V+att (Tian et al., ECCV 2018). Rolul fiecarui
strat este descris in `src/models.py`:

- **Bi-LSTM** (`lstm_audio`, `lstm_video`): contextul temporal - starea fiecarei secunde
  depinde de secundele anterioare si de cele urmatoare (2 x 128 = 256 valori).
- **Atentia** (`affine_audio`, `affine_video`, `affine_v`, `affine_g`, `affine_h`): audio si
  cele 49 de regiuni video sunt proiectate intr-un spatiu comun; pentru fiecare regiune se
  calculeaza un scor `w_h^T tanh(W_v v_r + W_g a)`, softmax peste regiuni, iar vectorul
  vizual al secundei este media ponderata a regiunilor (unde in imagine e sursa sunetului).
- **Fuziunea**: concatenarea iesirilor celor doua Bi-LSTM (256 + 256 = 512).
- **Clasificatorul** (`L1`, `L2`): MLP aplicat fiecarei secunde, cu 64 de neuroni ascunsi
  si 29 de iesiri (logits).

Functia de cost implicita (`ave`) este cea din implementarea originala: softmax pe
logits, apoi `MultiLabelSoftMarginLoss` fata de eticheta one-hot. Alternativa: `ce`
(entropie incrucisata). Metrica: acuratetea la nivel de segment de 1 s.

## Antrenare, testare, grafice

Parametrii impliciti (`src/config.py`, `TrainingParams`): 300 de epoci, batch 64,
Adam cu lr 1e-3, StepLR x0.1 la 15000 de pasi, costul `ave`, features nenormalizate,
fara augmentare, seed 3344. Datele de antrenare sunt amestecate la fiecare epoca.

### Rezultate

Fiecare antrenare scrie in `runs/<experiment>/<configuratie>/seed_<seed>/`:

| fisier | continut | pe git |
|--------|----------|:------:|
| `best.pt` | checkpoint complet la cea mai buna acuratete pe validare | nu |
| `last.pt` | checkpoint complet dupa ultima epoca (pentru `--resume`) | nu |
| `history.json` | cost si acuratete pe train/validare, lr, durata - pe epoci | da |
| `results.json` | parametrii si cel mai bun rezultat pe validare | da |
| `train.log` | jurnalul antrenarii | da |
| `loss.png`, `accuracy.png` | evolutia costului / acuratetii pe train si validare (+ test) | da |
| `test_results.json` | metricile pe test si validare, pentru `best` si `last` | da |
| `confusion_matrix.png` | matricea de confuzie pe test | da |
| `predictions_<model>.npz` | predictiile si probabilitatile per segment | nu |

In `runs/<experiment>/`: `comparison_loss.png`, `comparison_val_loss.png`,
`comparison_val_accuracy.png` (curbele configuratiilor suprapuse) si `test_accuracy.png`.

### Checkpoint si reluare

`best.pt` si `last.pt` contin: ponderile, starea optimizatorului (momentele Adam), starea
scheduler-ului, epoca curenta, cel mai bun rezultat, istoricul curbelor, starea
generatoarelor aleatoare (Python, NumPy, PyTorch CPU si CUDA) si parametrii antrenarii.
Fisierul se scrie atomic (temporar + redenumire), deci o intrerupere in timpul salvarii
nu strica checkpoint-ul anterior. `last.pt` se salveaza dupa fiecare epoca.

Cu `--resume`, antrenarea continua de la epoca urmatoare, cu aceiasi parametri (din
checkpoint). Pentru ca si starea RNG este restaurata, amestecarea datelor continua
identic: s-a verificat ca 2 epoci + reluare pana la 4 dau acelasi istoric, valoare cu
valoare, ca 4 epoci fara intrerupere (pentru `audio_only` si `av_att`).

## Comenzi

Toate se ruleaza din radacina proiectului, cu `.venv` activat.

| comanda | ce face |
|---------|---------|
| `python -m scripts.make_splits` | regenereaza `data/splits/*.txt` |
| `python -m scripts.check_data` | verifica split-urile, distributia claselor si DataLoader-ele |
| `python -m scripts.model_summary` | creeaza cele 3 modele, afiseaza straturile, formele si parametrii |
| `python -m src.train --configs audio_only video_only av_att` | antreneaza configuratiile (300 de epoci) |
| `python -m src.train --configs av_att --resume` | continua antrenarea din `last.pt` |
| `python -m src.train --configs av_att --resume --epochs 400` | prelungeste o antrenare terminata |
| `python -m src.train --configs av_att --overwrite` | reia antrenarea de la zero |
| `python -m src.evaluate --configs audio_only video_only av_att` | testeaza `best.pt` pe test |
| `python -m src.evaluate --configs av_att --model last` | testeaza modelul din ultima epoca |
| `python -m src.plotting --experiment baseline` | regenereaza toate graficele unui experiment |

Optiuni utile pentru `src.train`: `--epochs`, `--batch-size`, `--learning-rate`,
`--weight-decay`, `--lr-step-size`, `--lr-gamma`, `--loss {ave,ce}`, `--normalize`,
`--augment`, `--val-every`, `--seed`, `--experiment`, `--num-workers`. Ctrl+C opreste
antrenarea; ultimul checkpoint ramane valid si se poate relua cu `--resume`.
