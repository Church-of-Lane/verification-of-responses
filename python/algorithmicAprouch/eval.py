"""Human baseline and final evaluation: every number in the results table comes from here.

    python eval.py --human                          # data/human_base_line.xlsx -> human_eval.csv
    python eval.py --human a.xlsx b.xlsx --names Kirill Roman    # several labellers (+ Cohen's kappa)
    python eval.py                                  # results table from the five CSVs

--human reads the labelled Excel sheet(s) (first sheet, columns id, text, label), checks every
row against data/human.csv (which holds the true labels), and writes (in data/results/)
    human_eval.csv       true label,text in the first two columns, then label,text per labeller
                         (two header rows: source names, then column names)
    human_results.txt    metrics with 95% intervals, confusion matrix, every mistake, agreement

The default run reads
    data/ground_truth.csv              true labels for the full test set     (label,text)
    data/results/symbolic_eval.csv     symbolic predictions, full test set   (label,text)
    data/results/ml_eval.csv           deep learning predictions             (label,text)
    data/results/llm_eval.csv          LLM predictions (INVALID = wrong)     (label,text)
    data/results/human_eval.csv        human subset (made by --human)
and writes data/results/eval_results.txt. Every prediction file is in the same order as
ground_truth.csv. The human subset is part of the test set, so the other approaches are scored
on it by finding the same texts. A prediction file that does not exist yet is skipped.

Uncertainty:
    Accuracy, recall and specificity are proportions, so they get Wilson 95% intervals.
    F1 is not a proportion, so it gets a 95% percentile bootstrap interval (fixed seed).
    Pairs of approaches are compared with an exact McNemar test, which only looks at the
    messages where exactly one of the two is correct (all approaches see the same messages).
"""
import argparse
import csv
import math
import random
import sys
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
RESULTS = DATA / "results"
GROUND_TRUTH = DATA / "ground_truth.csv"
HUMAN_TRUTH = DATA / "human.csv"
HUMAN_XLSX = DATA / "human_base_line.xlsx"
HUMAN_EVAL = RESULTS / "human_eval.csv"
PREDICTIONS = {
    "Symbolic": RESULTS / "symbolic_eval.csv",
    "Deep learning": RESULTS / "ml_eval.csv",
    "LLM": RESULTS / "llm_eval.csv",
}

Z = 1.959964          # 95% two-sided normal quantile
N_BOOT = 2000
SEED = 211

OUT = []


def say(line=""):
    OUT.append(line)


def save(path):
    """Write everything said so far to path, then print it."""
    text = "\n".join(OUT) + "\n"
    RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    sys.stdout.reconfigure(errors="replace")      # some messages contain characters the console can't show
    print(text)
    print(f"Wrote {path}")


# ---------------------------------------------------------------- metrics

def metrics(labels, preds):
    """Spam is the positive class. Anything that isn't the true label (e.g. INVALID) is wrong."""
    TP = sum(l == "spam" and p == "spam" for l, p in zip(labels, preds))
    TN = sum(l == "ham" and p == "ham" for l, p in zip(labels, preds))
    FN = sum(l == "spam" and p != "spam" for l, p in zip(labels, preds))
    FP = sum(l == "ham" and p != "ham" for l, p in zip(labels, preds))

    def div(a, b): return a / b if b else 0.0
    precision, recall = div(TP, TP + FP), div(TP, TP + FN)
    specificity = div(TN, TN + FP)
    return {
        "n": len(labels), "TP": TP, "FP": FP, "TN": TN, "FN": FN,
        "invalid": sum(p not in ("spam", "ham") for p in preds),
        "accuracy": div(TP + TN, len(labels)),
        "precision": precision,
        "recall": recall,
        "f1": div(2 * precision * recall, precision + recall),
        "specificity": specificity,
        "balanced_acc": (recall + specificity) / 2,
        "fpr": div(FP, FP + TN),
        "fnr": div(FN, FN + TP),
    }


def wilson(k, n):
    """Wilson 95% interval for k successes out of n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_f1(labels, preds):
    """95% percentile bootstrap interval for F1, resampling messages with replacement."""
    cells = []
    for l, p in zip(labels, preds):
        if l == "spam":
            cells.append("TP" if p == "spam" else "FN")
        else:
            cells.append("TN" if p == "ham" else "FP")
    rng = random.Random(SEED)
    scores = []
    for _ in range(N_BOOT):
        c = Counter(rng.choices(cells, k=len(cells)))
        denom = 2 * c["TP"] + c["FP"] + c["FN"]
        scores.append(2 * c["TP"] / denom if denom else 0.0)
    scores.sort()
    return scores[int(0.025 * N_BOOT)], scores[int(0.975 * N_BOOT) - 1]


def mcnemar(labels, preds_a, preds_b):
    """Exact two-sided McNemar test. Returns (only A right, only B right, p-value)."""
    a_only = sum(a == l and b != l for l, a, b in zip(labels, preds_a, preds_b))
    b_only = sum(b == l and a != l for l, a, b in zip(labels, preds_a, preds_b))
    n = a_only + b_only
    if n == 0:
        return a_only, b_only, 1.0
    tail = sum(math.comb(n, k) for k in range(min(a_only, b_only) + 1))
    return a_only, b_only, min(1.0, 2 * tail / 2 ** n)


def cohen_kappa(a, b):
    """Agreement between two labellers beyond chance."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


# ---------------------------------------------------------------- reporting

def table(title, results):
    """One row per approach with every metric."""
    say(f"\n===== {title} (positive class = spam) =====")
    header = (f"{'Approach':<24}{'n':>6}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}"
              f"{'Spec':>8}{'BalAcc':>8}{'FPR':>8}{'FNR':>8}{'TP':>6}{'FP':>6}{'TN':>6}{'FN':>6}{'Inv':>5}")
    say(header)
    say("-" * len(header))
    for name, m in results.items():
        say(f"{name:<24}{m['n']:>6}{m['accuracy']:>8.4f}{m['precision']:>8.4f}{m['recall']:>8.4f}"
            f"{m['f1']:>8.4f}{m['specificity']:>8.4f}{m['balanced_acc']:>8.4f}{m['fpr']:>8.4f}"
            f"{m['fnr']:>8.4f}{m['TP']:>6}{m['FP']:>6}{m['TN']:>6}{m['FN']:>6}{m['invalid']:>5}")


def uncertainty(title, labels, preds_by_name):
    """Point estimate and 95% interval for accuracy, recall, specificity and F1."""
    say(f"\n----- {title}: 95% intervals (Wilson; F1 = bootstrap, {N_BOOT} resamples) -----")
    say(f"{'Approach':<24}{'Accuracy':>24}{'Recall':>24}{'Specificity':>24}{'F1':>24}")
    for name, preds in preds_by_name.items():
        m = metrics(labels, preds)
        acc = wilson(m["TP"] + m["TN"], m["n"])
        rec = wilson(m["TP"], m["TP"] + m["FN"])
        spec = wilson(m["TN"], m["TN"] + m["FP"])
        f1 = bootstrap_f1(labels, preds)
        cell = lambda v, ci: f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"
        say(f"{name:<24}{cell(m['accuracy'], acc):>24}{cell(m['recall'], rec):>24}"
            f"{cell(m['specificity'], spec):>24}{cell(m['f1'], f1):>24}")


def mcnemar_table(title, labels, preds_by_name):
    """Exact McNemar test for every pair of approaches."""
    if len(preds_by_name) < 2:
        return
    say(f"\n----- {title}: pairwise exact McNemar test -----")
    say(f"{'A':<24}{'B':<24}{'only A right':>14}{'only B right':>14}{'p-value':>12}")
    for a, b in combinations(preds_by_name, 2):
        a_only, b_only, p = mcnemar(labels, preds_by_name[a], preds_by_name[b])
        say(f"{a:<24}{b:<24}{a_only:>14}{b_only:>14}{p:>12.2g}")


# ---------------------------------------------------------------- human baseline (--human)

def read_human_truth():
    """{id: (label, text)} from human.csv."""
    with open(HUMAN_TRUTH, newline="", encoding="utf-8") as f:
        return {int(r["id"]): (r["label"], r["text"]) for r in csv.DictReader(f)}


def read_sheet(path, truth):
    """{id: label} from the first sheet of a workbook; anything but spam/ham becomes INVALID."""
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    header = [str(h).strip().lower() if h is not None else "" for h in next(rows)]
    try:
        c_id, c_text, c_label = header.index("id"), header.index("text"), header.index("label")
    except ValueError:
        raise SystemExit(f"{path.name}: first sheet needs the columns id, text, label (found {header})")

    labels = {}
    for r in rows:
        if r is None or r[c_id] in (None, ""):
            continue
        i = int(r[c_id])
        if i not in truth:
            raise SystemExit(f"{path.name}: id {i} is not in human.csv")
        if " ".join(str(r[c_text]).split()) != " ".join(truth[i][1].split()):
            raise SystemExit(f"{path.name}: the text of id {i} differs from human.csv")
        label = str(r[c_label] or "").strip().lower()
        labels[i] = label if label in ("spam", "ham") else "INVALID"

    missing = sorted(set(truth) - set(labels))
    if missing:
        raise SystemExit(f"{path.name}: no row for ids {missing}")
    return labels


def human(paths, names):
    names = names or [p.stem for p in paths]
    if len(names) != len(paths):
        raise SystemExit("give one name per workbook")

    truth = read_human_truth()
    ids = sorted(truth)
    true_labels = [truth[i][0] for i in ids]
    texts = [truth[i][1] for i in ids]
    preds = {}
    for name, path in zip(names, paths):
        sheet = read_sheet(path, truth)
        preds[name] = [sheet[i] for i in ids]

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(HUMAN_EVAL, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Origin", ""] + [x for n in names for x in (n, "")])
        w.writerow(["label", "text"] * (1 + len(names)))
        for k in range(len(ids)):
            w.writerow([true_labels[k], texts[k]] + [x for n in names for x in (preds[n][k], texts[k])])

    say(f"Human baseline: {len(ids)} test messages "
        f"(spam: {true_labels.count('spam')}, ham: {true_labels.count('ham')}). Positive class = spam.")
    say(f"Run: {datetime.now():%Y-%m-%d %H:%M}   Sources: " + ", ".join(p.name for p in paths))
    say()
    for name, p in preds.items():
        m = metrics(true_labels, p)
        acc = wilson(m["TP"] + m["TN"], m["n"])
        rec = wilson(m["TP"], m["TP"] + m["FN"])
        spec = wilson(m["TN"], m["TN"] + m["FP"])
        f1 = bootstrap_f1(true_labels, p)
        for line in (f"===== {name} =====",
                     "               pred spam  pred ham",
                     f"  actual spam  {m['TP']:>9}  {m['FN']:>8}",
                     f"   actual ham  {m['FP']:>9}  {m['TN']:>8}",
                     f"Accuracy          : {m['accuracy']:.4f}   95% CI [{acc[0]:.3f}, {acc[1]:.3f}]",
                     f"Precision         : {m['precision']:.4f}",
                     f"Recall            : {m['recall']:.4f}   95% CI [{rec[0]:.3f}, {rec[1]:.3f}]",
                     f"Specificity       : {m['specificity']:.4f}   95% CI [{spec[0]:.3f}, {spec[1]:.3f}]",
                     f"F1 score          : {m['f1']:.4f}   95% CI [{f1[0]:.3f}, {f1[1]:.3f}] (bootstrap)",
                     f"Balanced accuracy : {m['balanced_acc']:.4f}",
                     f"Invalid / blank   : {m['invalid']}   (counted as wrong)",
                     "", "Mistakes:"):
            say(line)
        wrong = [k for k in range(len(ids)) if p[k] != true_labels[k]]
        for k in wrong:
            say(f"  id {ids[k]:>3}  true {true_labels[k]:<4}  human {p[k]:<7}  {texts[k][:150]}")
        if not wrong:
            say("  none")
        say()

    if len(names) > 1:
        say("===== Agreement between labellers =====")
        for a, b in combinations(names, 2):
            same = sum(x == y for x, y in zip(preds[a], preds[b]))
            say(f"{a} vs {b}: agree on {same}/{len(ids)}, Cohen's kappa = {cohen_kappa(preds[a], preds[b]):.3f}")

    save(RESULTS / "human_results.txt")
    print(f"Wrote {HUMAN_EVAL}")


# ---------------------------------------------------------------- final table (default)

def read_label_text(path):
    """List of (label, text) rows from a label,text CSV."""
    with open(path, newline="", encoding="utf-8") as f:
        return [(row["label"], row["text"]) for row in csv.DictReader(f)]


def read_human_eval(path):
    """(true labels, texts, {labeller: labels}) from human_eval.csv (two header rows)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    names = [rows[0][c] for c in range(2, len(rows[0]), 2)]
    body = [r for r in rows[2:] if r and r[0]]
    for r in body:
        if any(r[c] != r[1] for c in range(3, len(r), 2)):
            raise ValueError(f"human_eval.csv: the text columns differ: {r[1]!r}")
    labellers = {name: [r[2 + 2 * k] for r in body] for k, name in enumerate(names)}
    return [r[0] for r in body], [r[1] for r in body], labellers


def final():
    truth = read_label_text(GROUND_TRUTH)
    true_labels = [label for label, _ in truth]
    texts = [text for _, text in truth]

    say(f"Final evaluation. Run: {datetime.now():%Y-%m-%d %H:%M}")
    preds = {}
    for name, path in PREDICTIONS.items():
        if not path.exists():
            say(f"(skipped {name}: {path.name} not found)")
            continue
        rows = read_label_text(path)
        if [text for _, text in rows] != texts:
            raise ValueError(f"{path.name} does not line up with ground_truth.csv")
        preds[name] = [label for label, _ in rows]

    table(f"Full test set: {len(texts)} messages "
          f"(spam: {true_labels.count('spam')}, ham: {true_labels.count('ham')})",
          {name: metrics(true_labels, p) for name, p in preds.items()})

    if not HUMAN_EVAL.exists():
        raise SystemExit(f"{HUMAN_EVAL.name} not found: run  python eval.py --human  first")
    h_true, h_texts, labellers = read_human_eval(HUMAN_EVAL)
    index = {}
    for i, text in enumerate(texts):
        index.setdefault(text, i)
    missing = [t for t in h_texts if t not in index]
    if missing:
        raise ValueError(f"{len(missing)} human_eval messages are not in ground_truth.csv")
    idx = [index[t] for t in h_texts]
    if [true_labels[i] for i in idx] != h_true:
        raise ValueError("human_eval.csv true labels don't match ground_truth.csv")

    subset_preds = {f"Human ({name})": labels for name, labels in labellers.items()}
    for name, p in preds.items():
        subset_preds[name] = [p[i] for i in idx]
    table(f"Human evaluation subset: {len(idx)} messages "
          f"(spam: {h_true.count('spam')}, ham: {h_true.count('ham')})",
          {name: metrics(h_true, p) for name, p in subset_preds.items()})

    uncertainty(f"Full test set (n={len(texts)})", true_labels, preds)
    mcnemar_table(f"Full test set (n={len(texts)})", true_labels, preds)
    uncertainty(f"Human subset (n={len(idx)})", h_true, subset_preds)
    mcnemar_table(f"Human subset (n={len(idx)})", h_true, subset_preds)
    save(RESULTS / "eval_results.txt")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--human", nargs="*", type=Path, metavar="XLSX",
                    help=f"build human_eval.csv from labelled workbook(s) (default: {HUMAN_XLSX.name})")
    ap.add_argument("--names", nargs="*", help="labeller names for --human, same order as the workbooks")
    args = ap.parse_args()
    if args.human is not None:
        human(args.human or [HUMAN_XLSX], args.names)
    else:
        final()


if __name__ == "__main__":
    main()
