import pandas as pd
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import libfmp.c3
from hmmlearn import hmm

#HMM paths for Template
outputPath = Path(sys.path[0] + "/Template HMM Predictions")

path = Path(sys.path[0] + "/Template Predictions")

#HMM paths for Machine Learning 
#outputPath = Path(sys.path[0] + "/ML HMM Predictions")

#path = Path(sys.path[0] + "/ML Predictions")

prediction_files = [file.as_posix() for file in path.rglob("*.txt") if file.is_file()]




#parse through files and apply HMM smoothing to predictions

#Currently just a silly very simple temp smoothing algorithm
for file in prediction_files:
    current_file = open(file, "r")

    #Prepping output path and filename
    outputName = str(file)
    outputName = outputName.removeprefix((str(path) + '/').replace("\\", '/'))
    outputName = outputName.removesuffix('.txt')
    outputFile = Path(str(outputPath) + f"/{outputName}_HMM.txt")

    #predictions of current file
    oldPredictions = current_file.readlines()

    model = hmm.CategoricalHMM(n_components=25, random_state=42)
    
    index = 0

    chords = []
    timestamps = []

    #extracting timestamps and chords
    for line in oldPredictions:
            
        chord = line.split(": ")[1]
        chord = chord.strip("\n")
        timestamp = line.split(": ")[0]

        timestamps.append(timestamp)
        chords.append(chord)

    
    unique_chords = sorted(set(chords))

    #encoding chords as integers for the hmm
    chord_to_int = {
        chord: i for i, chord in enumerate(unique_chords)
    }

    int_to_chord = {
        i: chord for chord, i in chord_to_int.items()
    }

    nChords = len(unique_chords)

    observations = np.array([[chord_to_int[chord]] for chord in chords])

    #setting up hmm
    model = hmm.CategoricalHMM(n_components=nChords, n_iter=100, random_state=42)

    model.startprob_ = np.full(nChords, 1.0/nChords)


    #setting up emissions prob
    emissionProb = np.full((nChords, nChords), 0.01 / max(nChords - 1, 1))

    np.fill_diagonal(emissionProb, 0.99)
    model.emissionprob_ = emissionProb

    #setting up transition prob
    transitionProb = np.full((nChords, nChords), 0.05 / max(nChords - 1, 1))

    np.fill_diagonal(transitionProb, 0.95)

    model.transmat_ = transitionProb

    #Viterbi decoding (using the hmm)
    hiddenStates = model.predict(observations)

    smoothedChords = [int_to_chord[state] for state in hiddenStates]

    #writing new smoothed chords to output file
    with open(outputFile, 'w') as output:
        for timestamp, chord in zip(timestamps, smoothedChords):
            output.write(f"{timestamp}: {chord}\n")
                    

            
            


   
    
