import numpy as np
import pandas as pd
import json
from pathlib import Path
import libfmp.c5
from sklearn.metrics import classification_report
from openpyxl import Workbook, load_workbook
from openpyxl.chart import BarChart, Reference, LineChart
from openpyxl.chart.series import SeriesLabel
from openpyxl.styles import Font

run_comp_flag = False   #change to true when running last file to get comparison page stats
version = "ML HMM Predictions"

def fmp_eval(num_chords, total_frames, label, song):
    ref = np.zeros((num_chords, total_frames))
    est = np.zeros((num_chords, total_frames))

    for idx in range(total_frames):
        ref[int(Y[idx]), idx] = 1
        est[int(c_prediction[idx]), idx] = 1

    P, R, F, TP, FP, FN = libfmp.c5.compute_eval_measures(ref, est)
    print_eval(P, R, F, TP, FP, FN, label, song)

def print_eval(P, R, F, TP, FP, FN, label, song):
    if label not in workbook.sheetnames:
        sheet = workbook.create_sheet(title = label)
        sheet.append(output_headers)
    
    sheet = workbook[label].append([song, round(P,4), round(R,4), round(F,4), TP, FP, FN, TP+FP])

def get_sheet_totals(page):
    data = list(workbook[page].values)
    df = pd.DataFrame(data[1:], columns=data[0])  # First row as column headers
    totals = [round(df["Precision"].mean(), 4), round(df["Recall"].mean(),4), round(df["F1-Score"].mean(),4)]
    totals += df[["TP", "FP", "FN", "Total Frames"]].sum().astype(int).tolist()
    workbook[page].insert_rows(2)   # Insert empty row at row 2
    for col_idx, val in enumerate(["Totals"]+totals, start=1):
        cell = workbook[page].cell(row=2, column=col_idx, value=val)
        cell.font = Font(bold =True)

    if page != "Comparisons":
        #change this so only CD songs get addded to comparisons sheet
        sub_df = df[df.iloc[:, 0].astype(str).str.startswith("CD")].copy()
        totals = [round(sub_df["Precision"].mean(), 4), round(sub_df["Recall"].mean(),4), round(sub_df["F1-Score"].mean(),4)]
        totals += sub_df[["TP", "FP", "FN", "Total Frames"]].sum().astype(int).tolist()
        workbook["Comparisons"].append([page] + totals)   

def get_chord_breakdown(ws_page):
    # Generate a full breakdown for all labels (0 through 23)
    report = classification_report(
        all_y, 
        all_pred, 
        labels=list(range(24)), 
        target_names=chord_ids[:24], 
        zero_division=0,
        output_dict= True
    )
    print_chord_breakdown(report, ws_page)

def print_chord_breakdown(report, ws_page):
    chord_headers = ["Chord", "Precision", "Recall", "F1-Score", "Support"]
    rows = [chord_headers]
    for chord, stat in report.items():
        if isinstance(stat, dict):
            rows.append([
                chord,
                round(stat["precision"], 4),
                round(stat["recall"], 4),
                round(stat["f1-score"], 4),
                int(stat["support"])
            ])
        elif chord == "accuracy":
            rows.append(["accuracy", "", "", round(stat, 4), int(report["weighted avg"]["support"])])    

    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row, start=11):  # 10 = Column J
            ws_page.cell(row=r_idx, column=c_idx, value=val)

def graph_chord_stats(ws_page):
    # Plot Chord results
    last_row = len([cell.value for cell in workbook[version]["A"] if cell.value is not None])
    chart = BarChart()
    chart.type = "col"
    chart.style = 47 #or 42
    chart.title = f"Accuracy by Chord for all {last_row-2} Songs"
    chart.grouping = "clustered"
    chart.y_axis.title = "Score"
    chart.x_axis.title = "Chord"
    chart.y_axis.scaling.min = 0
    chart.y_axis.scaling.max = 1
    chart.width = 24
    chart.height = 12
    y_values = Reference(workbook[version], min_col=12, max_col=14, min_row=1, max_row=25)
    x_values =  Reference(workbook[version], min_col=11, min_row=2, max_row=25)
    chart.add_data(y_values, titles_from_data=True)
    chart.set_categories(x_values)
    workbook[version].add_chart(chart, "Q1")

def graph_song_stats(ws_page):   
    # Plot libfmp evaluation results for all songs
    last_row = len([cell.value for cell in workbook[version]["A"] if cell.value is not None])
    chart = LineChart()
    chart.style = 47
    chart.y_axis.title = "Score"
    chart.x_axis.title = "Song #"
    chart.y_axis.scaling.min = 0
    chart.y_axis.scaling.max = 1
    chart.x_axis.scaling.max = last_row
    chart.width = 35
    chart.height = 12
    chart.title = f"Precision for all {last_row-2} Songs"
    y1_values = Reference(workbook[version],min_col=2, max_col=2, min_row=3, max_row=last_row)
    #y2_values = Reference(workbook[version],min_col=4, max_col=4, min_row=3, max_row=last_row)
    #x_values = Reference(workbook[version], min_col=1, min_row=3, max_row=last_row)
    chart.add_data(y1_values, titles_from_data=False)
    #chart.add_data(y2_values, titles_from_data=False)
    chart.series[0].title = SeriesLabel(v="Precision")
    #chart.series[1].title = SeriesLabel(v="F1-Score")
    #chart.set_categories(x_values)
    for s in chart.series:
        s.marker.symbol = "circle"
        s.marker.size = 4
        s.graphicalProperties.line.width = 22000 
    workbook[version].add_chart(chart, "Q27") 

# Generate chord labels
chord_ids = libfmp.c5.get_chord_labels(ext_minor='m', nonchord= True)
num_chords = len(chord_ids)

# Create/ Update output file
output_file = "Evaluation Results.xlsx"
output_headers = ['Song','Precision','Recall', 'F1-Score','TP','FP','FN','Total Frames']
if Path(output_file).exists():
    workbook = load_workbook(output_file)
else:
    workbook = Workbook()
    workbook.remove(workbook.active)
    sheet = workbook.create_sheet(title = 'Comparisons')
    sheet.append(['Test']+[ h for h in output_headers if h != 'Song'])

# Get prediction data
p_path = Path(version)
p_paths = [p_file.as_posix() for p_file in p_path.rglob("*.txt") if p_file.is_file()]
p_map = {
    Path(p_file).stem.partition("_Predictions")[0]: p_file
    for p_file in p_paths
}
# Get ground truth data from .json database
d_path = Path("Databases")
d_paths = [d_file.as_posix() for d_file in d_path.rglob("*.json") if d_file.is_file()]

# Create lists for chord accuracy across multiple files using classification_report()
all_y = []
all_pred = []

for d_file in d_paths:
    song = Path(d_file).stem
    if song not in p_map:
        continue

    p_file = p_map[song]
    with open(d_file, "r") as file:
        database = json.load(file)
    
    Y = np.array(database[song]['labels_Y'])
    all_y.extend(Y)
    total_frames = len(Y)
    with open(p_file, "r") as pf:
        predict = pf.read().splitlines()

    prediction = [e.split(": ") for e in predict]    
    c_prediction = np.array([chord_ids.index(chord[1]) for chord in prediction])
    all_pred.extend(c_prediction)
            
    # Only consider active chords, no N chords
    #active_chords = (Y != chord_ids.index('N'))
    #Y_active = Y[active_chords]
    #active_frames = len(Y_active)
    #pred_active = c_prediction[active_chords]
    #active_accuracy = np.mean(Y_active == pred_active)
    #print("Active chord accuracy excluding N:", active_accuracy)

    # Only run evaluation if both chord arrays are the same length
    if len(c_prediction) == total_frames:
        correct = (c_prediction == Y)
        total_correct = np.sum(correct)
        #print(f"Total matching frames: {total_correct}/{total_frames}")
        #print(f"Total Accuracy %: {(total_correct/total_frames)*100:.2f}")
                
        # Compute evaluation metrics
        fmp_eval(num_chords, total_frames, version, song)
        #fmp_eval(num_chords, active_frames, version + " No N's", song)

    else:
        print("Mismatching array lengths for predictions and ground truth")

# Total eval stats for each sheet and add totals to Comparisons page
ws = workbook[version]
get_sheet_totals(version)
#get_sheet_totals(version + " No N's")

# Calculates total accuracy of each chord for all songs tested
get_chord_breakdown(workbook[version])

# Print graphs for stats
graph_chord_stats(version)
graph_song_stats(version)

# Only run this when loading the last set of test files being evaluated
if run_comp_flag == True:
    #TODO: chord accuracy across all programs for 30 CD songs
    #get_chord_breakdown(workbook["Comparisons"])
    #graph_chord_stats("Comparisons")
    get_sheet_totals("Comparisons")
    

workbook.save(output_file)
workbook.close()