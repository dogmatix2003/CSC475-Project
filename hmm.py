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
for file in prediction_files:
    current_file = open(file, "r")

    #Prepping output path and filename
    outputName = str(file)
    outputName = outputName.removeprefix((str(path) + '/').replace("\\", '/'))
    outputName = outputName.removesuffix('.txt')
    outputFile = Path(str(outputPath) + f"/{outputName}_HMM.txt")

    #predictions of current file
    oldPredictions = current_file.readlines()
    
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


    #getting unique chords used in current song
    unique_chords = sorted(set(chords))

    #encoding chords as integers for the hmm to smooth
    chord_to_int = {
        chord: i for i, chord in enumerate(unique_chords)
    }
    #int back to chords for transforming hmm results into output
    int_to_chord = {
        i: chord for chord, i in chord_to_int.items()
    }
    
    #number of unique chords used in song
    nChords = len(unique_chords)

    #list of chord ints to be processed by the hmm
    observations = np.array([[chord_to_int[chord]] for chord in chords])

    #setting up hmm
    model = hmm.CategoricalHMM(n_components=nChords, n_iter=100, random_state=42)

    #setting initial state properties
    model.startprob_ = np.full(nChords, 1.0/nChords)

    #setting up emissions prob, how likely to trust original predictions
    emissionProb = np.full((nChords, nChords), 0.01 / max(nChords - 1, 1))

    np.fill_diagonal(emissionProb, 0.99)
    model.emissionprob_ = emissionProb

    #setting up transition prob, how much smoothing is done
    transitionProb = np.full((nChords, nChords), 0.05 / max(nChords - 1, 1))

    np.fill_diagonal(transitionProb, 0.95)

    model.transmat_ = transitionProb

    #Viterbi decoding (using the hmm to smooth)
    hiddenStates = model.predict(observations)

    #transforming the smoothed chord ints into chords for the output
    smoothedChords = [int_to_chord[state] for state in hiddenStates]

    #writing new smoothed chords to output file
    with open(outputFile, 'w') as output:
        for timestamp, chord in zip(timestamps, smoothedChords):
            output.write(f"{timestamp}: {chord}\n")
                    

            
            


   
    
