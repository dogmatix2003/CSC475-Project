"""Train on the 150 training songs, predict the 30 test songs"""
import argparse
import json
from pathlib import Path

import numpy as np

from ml import config
from ml.data import album_of, song_table, usable_songs
from ml.dataset import load_song
from ml.features import DEFAULT_SHIFTS
from ml.train import predict_probs, train_model

TEST_ALBUM = "10_-_The_Beatles"# both CDs = 30 test songs
OUT_DIR = config.REPO_ROOT / "ML Predictions"
DB_DIR = config.REPO_ROOT / "Databases"


def db_frames(name):
    """Number of frames for this song in the team database and none if the file is missing"""
    path = DB_DIR / f"{name}.json"
    if not path.exists():
        return None
    return json.load(open(path, encoding="utf-8"))[name]["metadata"]["total_frames"]


def write_predictions(name, classes):
    """One line per frame"""
    n = db_frames(name)
    if n is not None:# same number of frames as labels_Y in the database
        classes = np.concatenate([classes[:n], np.full(max(0, n - len(classes)), config.NO_CHORD)])
    with open(OUT_DIR / f"{name}_Predictions.txt", "w") as f:
        for i, c in enumerate(classes):
            f.write(f"{i * config.HOP / config.FS:.2f}s: {config.CLASS_NAMES[c]}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cnn", choices=["mlp", "cnn", "crnn"])
    ap.add_argument("--augment", default="none", choices=["none", "rotate", "pitch"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--audio_dir", default=None)
    args = ap.parse_args()

    table = usable_songs(song_table(args.audio_dir))
    is_test = table["lab_path"].map(album_of) == TEST_ALBUM
    shifts = DEFAULT_SHIFTS if args.augment == "pitch" else ()
    train_rows, test_rows = list(table[~is_test].itertuples()), list(table[is_test].itertuples())
    print(f"{len(train_rows)} training songs, {len(test_rows)} test songs")

    train = [load_song(r, shifts) for r in train_rows]
    test = [load_song(r) for r in test_rows]
    model, mean, std, _ = train_model(args.model, train, augment=args.augment, epochs=args.epochs)
    device = next(model.parameters()).device

    OUT_DIR.mkdir(exist_ok=True)
    prob_dir = config.OUTPUT_DIR / "probs" / args.model# saved for the HMM later
    prob_dir.mkdir(parents=True, exist_ok=True)
    correct = total = 0
    for row, song in zip(test_rows, test):
        name = Path(row.lab_path).stem# same name as the database file
        probs = predict_probs(model, args.model, song, mean, std, device=device)
        np.save(prob_dir / f"{name}.npy", probs)
        pred = probs.argmax(0)
        write_predictions(name, pred)
        correct += int((pred == song["classes"]).sum())
        total += len(pred)
    print(f"test frame accuracy {correct / total:.3f}")
    print(f"wrote {len(test)} files to {OUT_DIR}")
