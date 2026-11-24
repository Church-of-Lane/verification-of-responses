"""Compute every number in the results table from the five CSV files in data/.

    ground_truth.csv   true labels for the full test set          (label,text)
    symbolic_eval.csv  symbolic predictions, full test set          (label,text)
    ml_eval.csv        deep learning predictions, full test set     (label,text)
    llm_eval.csv       LLM predictions, full test set               (label,text; INVALID = wrong)
    human_eval.csv     human evaluation subset: true labels in the first two columns,
                       Kirill's labels in the last two (two header rows)

Every prediction file is in the same order as ground_truth.csv. The human subset is
part of the test set, so the other approaches are scored on it by finding the same texts.
"""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
GROUND_TRUTH = DATA / "ground_truth.csv"
HUMAN_EVAL = DATA / "human_eval.csv"
PREDICTIONS = {                 
    "Symbolic": DATA / "symbolic_eval.csv",
    "Deep learning (BiLSTM)": DATA / "ml_eval.csv",
    "LLM (gemma4:e4b, v3)": DATA / "llm_eval.csv",
}


def read_label_text(path):
    """List of (label, text) rows from a label,text CSV."""
    with open(path, newline="", encoding="utf-8") as f:
        return [(row["label"], row["text"]) for row in csv.DictReader(f)]


def read_human_eval(path):
    """(true labels, human labels, texts) from human_eval.csv, which has two header rows."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))[2:]              # skip "Origin,,Kirill," and "label,text,..."
    rows = [r for r in rows if r and r[0]]
    for r in rows:
        if r[1] != r[3]:
            raise ValueError(f"human_eval.csv: the two text columns differ: {r[1]!r}")
    return [r[0] for r in rows], [r[2] for r in rows], [r[1] for r in rows]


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


def print_table(title, results):
    """One row per approach with every metric."""
    print(f"\n===== {title} (positive class = spam) =====")
    header = (f"{'Approach':<24}{'n':>6}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}"
              f"{'Spec':>8}{'BalAcc':>8}{'FPR':>8}{'FNR':>8}{'TP':>6}{'FP':>6}{'TN':>6}{'FN':>6}{'Inv':>5}")
    print(header)
    print("-" * len(header))
    for name, m in results.items():
        print(f"{name:<24}{m['n']:>6}{m['accuracy']:>8.4f}{m['precision']:>8.4f}{m['recall']:>8.4f}"
              f"{m['f1']:>8.4f}{m['specificity']:>8.4f}{m['balanced_acc']:>8.4f}{m['fpr']:>8.4f}"
              f"{m['fnr']:>8.4f}{m['TP']:>6}{m['FP']:>6}{m['TN']:>6}{m['FN']:>6}{m['invalid']:>5}")


def main():
    truth = read_label_text(GROUND_TRUTH)
    true_labels = [label for label, _ in truth]
    texts = [text for _, text in truth]

    # every prediction file must have the same texts in the same order as ground_truth.csv
    preds = {}
    for name, path in PREDICTIONS.items():
        rows = read_label_text(path)
        if [text for _, text in rows] != texts:
            raise ValueError(f"{path.name} does not line up with ground_truth.csv")
        preds[name] = [label for label, _ in rows]

    # full test set
    full = {name: metrics(true_labels, p) for name, p in preds.items()}
    print_table(f"Full test set: {len(texts)} messages "
                f"(spam: {true_labels.count('spam')}, ham: {true_labels.count('ham')})", full)

    # human evaluation subset: find each human message in the test set
    h_true, h_human, h_texts = read_human_eval(HUMAN_EVAL)
    index = {}
    for i, text in enumerate(texts):
        index.setdefault(text, i)
    missing = [t for t in h_texts if t not in index]
    if missing:
        raise ValueError(f"{len(missing)} human_eval messages are not in ground_truth.csv")
    idx = [index[t] for t in h_texts]
    if [true_labels[i] for i in idx] != h_true:
        raise ValueError("human_eval.csv true labels don't match ground_truth.csv")

    subset = {"Human (Kirill)": metrics(h_true, h_human)}
    for name, p in preds.items():
        subset[name] = metrics(h_true, [p[i] for i in idx])
    print_table(f"Human evaluation subset: {len(idx)} messages "
                f"(spam: {h_true.count('spam')}, ham: {h_true.count('ham')})", subset)


if __name__ == "__main__":
    main()
