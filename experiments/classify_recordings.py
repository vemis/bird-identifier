"""Run Perch 2.0's own classifier on xeno-canto recordings and compare with their labels.

Usage:
    .venv/bin/python experiments/classify_recordings.py XC_ID [XC_ID ...]

Loads the model once, then for each recording prints its metadata label, the
top-5 species from the mean logits over windows, and the per-window top-1.
This checks the model, not retrieval: the app will guess species by kNN.
"""

import csv
import sys
from pathlib import Path

import birdid.embedding.gpu  # noqa: F401  (must come before TensorFlow)
import librosa  # noqa: E402
import numpy as np  # noqa: E402
from perch_hoplite.zoo import model_configs  # noqa: E402

DATASET = Path(__file__).resolve().parent.parent / "datasets" / "xeno-canto"

with open(DATASET / "metadata.csv", newline="") as f:
    metadata = {row["id"]: row for row in csv.DictReader(f)}

model = model_configs.load_model_by_name("perch_v2")
# The eBird class list fails to load, so pick the class list matching the 'label' logits by size.
classes = next(cl.classes for cl in model.class_list.values() if len(cl.classes) == 14795)

for xc_id in sys.argv[1:]:
    xc_id = xc_id.removeprefix("XC")
    row = metadata[xc_id]
    label = f"{row['gen']} {row['sp']}"
    audio, _ = librosa.load(DATASET / "audio" / row["file_name"], sr=model.sample_rate, mono=True)
    logits = model.embed(audio).logits["label"]  # [windows, classes], unlike embeddings no channel axis

    mean_logits = logits.mean(axis=0)
    ranking = np.argsort(mean_logits)[::-1]
    rank_of_label = int(np.where(np.array(classes)[ranking] == label)[0][0]) + 1
    window_top1 = [classes[i] for i in logits.argmax(axis=1)]

    print(f"\nXC{xc_id}  {label} ({row['en']}, {row['type']}), {len(audio) / model.sample_rate:.1f} s,"
          f" {row['rec']}, {row['cnt']}, uploaded {row['uploaded']}")
    print(f"  label rank: {rank_of_label}")
    for i in ranking[:5]:
        print(f"  {mean_logits[i]:6.2f}  {classes[i]}")
    print(f"  per-window top-1 ({len(window_top1)} windows): "
          f"{sum(c == label for c in window_top1)} correct, {sorted(set(window_top1) - {label}) or 'no others'}")
