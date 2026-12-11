# Machine Learning Part (Shihong Li)

Chord classifier using machine learning approach with data augmentation for DP4 project. The algorithm works on the constant-Q transform of a song and outputs one of 25 chord classes for each frame (12 major chords, 12 minor chords, and N for no chord).

## Files

| File | What it does |
|---|---|
| config.py | Settings: folders, sample rate (22050 Hz), hop size (2048), CQT size (144 bins, 6 octaves from C1, 2 bins per semitone), chord class names |
| data.py | Finds every song, matches it to its audio file, reads the simplified chord files and turns them into one chord label per frame |
| features.py | Computes the CQT for each song and saves it. Can also make pitch-shifted versions of each song |
| augment.py | CQT rotation: shifts the CQT up or down k semitones and moves the chord labels by the same amount |
| dataset.py | Feeds CQT frames and labels to PyTorch, with optional rotation or pitch shifting during training |
| models.py | Two models: MLP (simple classifier) and CNN |
| train.py | Trains a model and outputs a chord probability for every frame |
| predict.py | Trains on the training songs, predicts the test songs and writes the ML Predictions files |

## Train / test split

- Test: album 10, The Beatles (CD1 and CD2), 30 songs
- Train: the other 150 songs
- The split is by whole album, so no song from the test album is used in training.
- 10% of the training songs are kept aside to pick the best epoch.

## How to run

Put the audio in a folder called `The Beatles Audio` in the repo (not on GitHub), then run from the repo folder:

```
py -m ml.predict --model cnn --epochs 5
```

The first process involves computing CQT for all 180 songs and storing them into `ml_output` (not uploaded). The output of each song is stored in separate files into `ML Predictions` folder in the same format used in `Template Predictions` (i.e., one line per frame such as `0.19s: A#m`).

Other tests:

```
py -m ml.predict --model mlp --epochs 5
py -m ml.predict --model cnn --epochs 5 --augment rotate
py -m ml.features --shifts -5 -4 -3 -2 -1 1 2 3 4 5 6
py -m ml.predict --model cnn --epochs 5 --augment pitch
```

The `ml.features` line makes the pitch-shifted CQTs (12 keys in total) and must be run before the pitch test.

## Results

Frame accuracy on the 30 test songs (album 10):

| System | Frame accuracy |
|---|---|
| Template | 0.371 |
| Template + HMM | 0.404 |
| MLP | 0.612 |
| CNN, no augmentation | 0.674 |
| CNN + CQT rotation | 0.665 |
| CNN + pitch shifting | 0.672 |
| CNN + HMM | 0.675 |

- The CNN is clearly better than the MLP and the template baseline.
- CQT rotation and pitch shifting did not improve the CNN after 5 epochs of training.
- The HMM only helps the CNN a little, because the CNN already changes chord much less often than the template.

`ML Predictions` on GitHub holds the predictions of the CNN with no augmentation.

## Requirements

Python 3, PyTorch, librosa, NumPy, pandas
