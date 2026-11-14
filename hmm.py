import pandas as pd
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import libfmp.c3

#HMM paths for Template
outputPath = Path(sys.path[0] + "/Template HMM Predictions")

path = Path(sys.path[0] + "/Template Predictions")

#HMM paths for Machine Learning --FILL IN PATH--
#outputPath = Path(sys.path[0] + "")

#path = Path(sys.path[0] + "")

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

    
    index = 0

    with open(outputFile, "w") as output:
        for line in oldPredictions:
            
            chord = line.split(": ")[1]
            chord = chord.strip("\n")
            timestamp = line.split(": ")[0]
            

            if index > 0 and index < len(oldPredictions) - 1:
                prevchord = oldPredictions[index-1].split(": ")[1].strip("\n")
                nextchord = oldPredictions[index+1].split(": ")[1].strip("\n")

                if prevchord == nextchord and chord != prevchord:
                    chord = prevchord
                    

            output.write(timestamp + ": " + chord + "\n")
            
            index += 1

    output.close()
    
