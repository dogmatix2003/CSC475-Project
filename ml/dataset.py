"""PyTorch datasets: CQT frames + chord labels, with optional augmentation."""
import numpy as np
import torch
from torch.utils.data import Dataset

from ml import config
from ml.augment import rotate_cqt, transpose_classes
from ml.data import frame_classes, read_segments
from ml.features import cqt_path, get_cqt


#loading
def load_song(row, pitch_shifts=()):
    """CQT (+ pitch-shifted CQTs if they exist) and the chord class of every frame."""
    C = get_cqt(row.song_id, row.audio_path, 0)
    cqts = {0: C}
    for k in pitch_shifts:
        if k != 0 and cqt_path(row.song_id, k).exists():
            cqts[k] = np.load(cqt_path(row.song_id, k), mmap_mode="r")# read from disk, saves memory
    classes = frame_classes(read_segments(row.csv_path), C.shape[1])
    return {"song_id": row.song_id, "cqt": cqts, "classes": classes,
            "csv_path": row.csv_path, "fold": row.fold}


def compute_norm(songs):
    """Mean and std of every CQT bin over the training songs."""
    allc = np.concatenate([s["cqt"][0] for s in songs], axis=1)
    return allc.mean(axis=1, keepdims=True).astype(np.float32), \
        (allc.std(axis=1, keepdims=True) + 1e-6).astype(np.float32)


#MLP / CNN: one frame + context
class FrameDataset(Dataset):
    """One example = one frame with `context` frames on each side -> (1, 144, 2*context+1), class 0-24."""

    def __init__(self, songs, mean, std, context=config.CONTEXT, augment="none", shifts=None):
        self.c, self.augment = context, augment# augment: 'none', 'rotate' or 'pitch'
        self.shifts = list(shifts) if shifts is not None else list(range(-5, 7))
        self.mean, self.std = mean, std
        self.songs = songs
        self.index = [(i, n) for i, s in enumerate(songs) for n in range(len(s["classes"]))]# (song, frame)
        self.padded = [np.pad((s["cqt"][0] - mean) / std, ((0, 0), (context, context))).astype(np.float32)
                       for s in songs]

    def __len__(self):
        return len(self.index)

    def _patch(self, i, n, k):
        if k == 0 or self.augment == "rotate":
            p = self.padded[i][:, n:n + 2 * self.c + 1]
            return rotate_cqt(p, k) if k else p
        C = self.songs[i]["cqt"][k]# pitch: cut the patch out of the shifted CQT
        lo, hi = n - self.c, n + self.c + 1
        p = np.asarray(C[:, max(lo, 0):min(hi, C.shape[1])])
        p = np.pad(p, ((0, 0), (max(0, -lo), max(0, hi - C.shape[1]))))
        return ((p - self.mean) / self.std).astype(np.float32)

    def __getitem__(self, idx):
        i, n = self.index[idx]
        k = 0
        if self.augment == "rotate":
            k = int(np.random.choice(self.shifts))# random key for this example
        elif self.augment == "pitch":
            k = int(np.random.choice(list(self.songs[i]["cqt"].keys())))# only shifts that were computed
        patch = self._patch(i, n, k)
        label = int(transpose_classes([self.songs[i]["classes"][n]], k)[0])# label moves with the CQT
        return torch.from_numpy(np.ascontiguousarray(patch))[None], label
