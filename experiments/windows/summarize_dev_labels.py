"""Merge hand labels for the 40-sample and the other 62 dev questions; compare answer_windows (aw) to main on all 102 dev."""
import json
from math import comb
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "results" / "windows"
S = {"wrong": 0, "partly": 1, "good": 2}
a = json.load(open(R / "aw40_hand_labels.json"))["rows"]
b = json.load(open(R / "aw_dev_rest_hand_labels.json"))["labels"]
rows = [(r["query_id"], r["main"], r["answer_windows"], "sample40") for r in a] + [(q, v["main"], v["aw"], "rest62") for q, v in b.items()]
def sign_p(better, worse):
    n = better + worse
    if n == 0: return 1.0
    k = min(better, worse)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
def stats(rs, tag):
    n = len(rs); bt = sum(S[x[2]] > S[x[1]] for x in rs); ws = sum(S[x[2]] < S[x[1]] for x in rs)
    m = lambda i, lab: sum(x[i] == lab for x in rs)
    um = sum(x[1] != "wrong" for x in rs); ua = sum(x[2] != "wrong" for x in rs)
    ms = sum(S[x[1]] for x in rs) / 2 / n; as_ = sum(S[x[2]] for x in rs) / 2 / n
    print(f"{tag}: n={n} better={bt} worse={ws} same={n-bt-ws} sign p={sign_p(bt,ws):.3f} | "
          f"main good/partly/wrong={m(1,'good')}/{m(1,'partly')}/{m(1,'wrong')} usable={um} | "
          f"aw good/partly/wrong={m(2,'good')}/{m(2,'partly')}/{m(2,'wrong')} usable={ua} | mean score main {ms:.3f} aw {as_:.3f}")
    return bt, ws
stats([r for r in rows if r[3] == "sample40"], "sample40")
stats([r for r in rows if r[3] == "rest62"], "rest62  ")
stats(rows, "ALL dev ")
