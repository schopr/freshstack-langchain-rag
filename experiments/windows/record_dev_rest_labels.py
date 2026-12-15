"""Record my hand labels for the 62 dev answers not in the 40-sample (answer_windows vs main).
Labels: g=good p=partly w=wrong. For the 21 originally labelled questions, main = the stored label
(results/qualitative_labels_dev.json); for the other 41 I labelled main and new in one pass (not blind)."""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "results" / "windows"
T = """75864073 g g|75952371 p w|76185221 p p|76244938 w w|76265631 w w|76288582 g g|76313568 w w|76400798 w w|76421921 w w|76451997 w w
76501723 g p|76551067 g g|76633711 p p|76669635 w g|76864606 w w|76880224 g g|76906469 w w|76980939 g g|77018045 g p|77043020 g w
77045559 w p|77081638 w p|77082429 w w|77089465 g g|77438980 g p|77446419 p w|77457590 p p|77533040 p w|77536364 p p|77557699 p p
77561864 g p|77570745 w w|77644218 g g|77645110 p p|77660869 w w|77679383 p p|77714704 g g|77744941 g p|77753658 g p|77762811 w w
77782167 g p|77797689 p w|77921898 w w|77947395 w w|77981098 w w|77990896 p p|77998898 p w|78005051 g g|78048414 p p|78128795 w w
78145421 w p|78165764 p p|78199269 w w|78216871 w p|78269598 p w|78322637 p p|78352032 p p|78352556 w w|78409544 g p|78503869 g p
78549270 p p|78574282 g g"""
name = {"g": "good", "p": "partly", "w": "wrong"}
out = {}
for row in T.replace("\n", "|").split("|"):
    q, m, n = row.split()
    out[q] = {"main": name[m], "aw": name[n]}
assert len(out) == 62, len(out)
dest = R / "aw_dev_rest_hand_labels.json"
if dest.exists(): sys.exit("exists, not overwriting")
dest.write_text(json.dumps({"_how": "hand labels by Claude vs reference+nuggets; main labels for 21 questions come from qualitative_labels_dev.json, others labelled in the same pass (not blind)", "labels": out}, indent=1))
print("wrote", dest, len(out))
