"""Inference for the deep learning approach: load trained weights and predict.

    python ml_inference.py                    # predicts the message in data/sample.csv
    python ml_inference.py "some text"        # predicts the given text
    python ml_inference.py --eval             # scores val, test and the human subset
    python ml_inference.py --version v1 ...   # use another trained version (default: the one
                                              # ml_train.py chose by validation F1)

Needs, from ml_train.py (in data/results/ml/<version>/): model.keras, vocab.json, config.json.

--eval writes (in data/results/)
    ml_eval.csv           label,text   predictions for the full test set, same order as ground_truth.csv
    ml/ml_results.txt     metrics with 95% intervals, confusion matrices, timing, example test mistakes
"""
import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import keras
from keras import layers

DATA = Path(__file__).resolve().parents[2] / "data"
RESULTS = DATA / "results"
ML_DIR = RESULTS / "ml"
SAMPLE_PATH = DATA / "sample.csv"
N_EXAMPLES = 5
SEED = 211


def best_version():
    summary = ML_DIR / "ml_summary.json"
    if not summary.exists():
        raise SystemExit(f"{summary} not found: run ml_train.py first")
    return json.loads(summary.read_text(encoding="utf-8"))["best_version"]


def load(version):
    """(model, vectorizer, config) for a trained version."""
    folder = ML_DIR / version
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    vectorizer = layers.TextVectorization(output_sequence_length=cfg["SEQ_LEN"], standardize=None,
                                          vocabulary=vocab[2:])     # first two entries are padding and [UNK]
    model = keras.models.load_model(folder / "model.keras")
    return model, vectorizer, cfg


def predict(model, vectorizer, texts, batch_size=256):
    """(labels, spam probabilities) for a list of texts."""
    probs = model.predict(vectorizer(texts), batch_size=batch_size, verbose=0).ravel()
    return ["spam" if p > 0.5 else "ham" for p in probs], probs


# ---------------------------------------------------------------- evaluation (--eval)

def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [(r["label"], r["text"]) for r in csv.DictReader(f)]


def report(title, rows, preds, seconds, metrics, wilson, bootstrap_f1):
    labels = [label for label, _ in rows]
    m = metrics(labels, preds)
    acc = wilson(m["TP"] + m["TN"], m["n"])
    rec = wilson(m["TP"], m["TP"] + m["FN"])
    spec = wilson(m["TN"], m["TN"] + m["FP"])
    f1 = bootstrap_f1(labels, preds)
    return [f"===== {title}: {m['n']} messages (spam: {labels.count('spam')}, ham: {labels.count('ham')}) =====",
            "               pred spam  pred ham",
            f"  actual spam  {m['TP']:>9}  {m['FN']:>8}",
            f"   actual ham  {m['FP']:>9}  {m['TN']:>8}",
            f"Accuracy          : {m['accuracy']:.4f}   95% CI [{acc[0]:.3f}, {acc[1]:.3f}]",
            f"Precision         : {m['precision']:.4f}",
            f"Recall            : {m['recall']:.4f}   95% CI [{rec[0]:.3f}, {rec[1]:.3f}]",
            f"Specificity       : {m['specificity']:.4f}   95% CI [{spec[0]:.3f}, {spec[1]:.3f}]",
            f"F1 score          : {m['f1']:.4f}   95% CI [{f1[0]:.3f}, {f1[1]:.3f}] (bootstrap)",
            f"Balanced accuracy : {m['balanced_acc']:.4f}",
            f"Time              : {seconds * 1e3:.2f} ms per message (CPU, batch 256)",
            ""]


def examples(rows, preds, probs):
    """A few random false positives and false negatives with the model's spam probability."""
    rng = random.Random(SEED)
    out = []
    for kind, true, pred in (("False positives (ham called spam)", "ham", "spam"),
                             ("False negatives (spam called ham)", "spam", "ham")):
        idx = [i for i, (l, _) in enumerate(rows) if l == true and preds[i] == pred]
        out.append(f"===== {kind}: {len(idx)} in total, {min(N_EXAMPLES, len(idx))} random examples =====")
        for i in sorted(rng.sample(idx, min(N_EXAMPLES, len(idx)))):
            out.append(f"  [p(spam) = {probs[i]:.3f}]  {rows[i][1][:160]}")
        out.append("")
    return out


def evaluate(version):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithmicAprouch"))
    from eval import bootstrap_f1, metrics, wilson     # same metric code as the final evaluation
    tools = (metrics, wilson, bootstrap_f1)

    model, vectorizer, cfg = load(version)
    sets = {"Validation set (development)": read(DATA / "val.csv"),
            "Test set": read(DATA / "ground_truth.csv")}
    with open(DATA / "human.csv", newline="", encoding="utf-8") as f:
        sets["Human subset (50 test messages)"] = [(r["label"], r["text"]) for r in csv.DictReader(f)]

    predict(model, vectorizer, ["warm up"])            # first call builds the graph; keep it out of the timing
    out = [f"Deep learning approach: BiLSTM {version} ({cfg['tuned']} = {cfg[cfg['tuned']]}), "
           f"best epoch {cfg['best_epoch']}, {cfg['parameters']} parameters. Positive class = spam.",
           f"Run: {datetime.now():%Y-%m-%d %H:%M}", ""]
    for title, rows in sets.items():
        start = time.perf_counter()
        preds, probs = predict(model, vectorizer, [text for _, text in rows])
        seconds = (time.perf_counter() - start) / len(rows)
        out += report(title, rows, preds, seconds, *tools)
        if title == "Test set":
            test_rows, test_preds, test_probs = rows, preds, probs

    with open(RESULTS / "ml_eval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "text"])
        w.writerows(zip(test_preds, (text for _, text in test_rows)))

    out += ["Example mistakes below are from the test set, for the failure analysis.", ""]
    out += examples(test_rows, test_preds, test_probs)
    text = "\n".join(out)
    (ML_DIR / "ml_results.txt").write_text(text + "\n", encoding="utf-8")
    sys.stdout.reconfigure(errors="replace")
    print(text)
    print(f"Wrote {RESULTS / 'ml_eval.csv'} and {ML_DIR / 'ml_results.txt'}")


def predict_one(version, text=None):
    """Print the prediction for the given text, or for the message in sample.csv."""
    truth = None
    if text is None:
        with open(SAMPLE_PATH, newline="", encoding="utf-8") as f:
            row = next(csv.DictReader(f))
        text, truth = row["text"], row["label"]
    model, vectorizer, _ = load(version)
    (label,), (prob,) = predict(model, vectorizer, [text])
    print(f"Model     : BiLSTM {version}")
    print(f"Message   : {text}")
    print(f"Prediction: {label}   (p(spam) = {prob:.3f})")
    if truth is not None:
        print(f"True label: {truth}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="message to classify (default: data/sample.csv)")
    ap.add_argument("--eval", action="store_true", help="score val, test and the human subset")
    ap.add_argument("--version", help="trained version to use (default: best by validation F1)")
    args = ap.parse_args()
    version = args.version or best_version()
    if args.eval:
        evaluate(version)
    else:
        predict_one(version, " ".join(args.text) if args.text else None)
