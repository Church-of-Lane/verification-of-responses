"""Train the deep learning approach (embedding + bidirectional LSTM) for every version.

    python ml_train.py                  # train all versions
    python ml_train.py --version v2     # train one version (the summary still covers all trained ones)

Hyperparameter search: the versions differ ONLY in the LSTM size (units per direction); every
other setting is fixed (see FIXED). For each version, the weights from the epoch with the lowest
validation loss are kept (ModelCheckpoint); training stops after PATIENCE epochs without
improvement. The best version is chosen by validation F1 (ties: lower validation loss).
The test set is never read here - it is used once, by ml_inference.py --eval.

Outputs (in data/results/ml/)
    <version>/model.keras             weights of the best epoch (used by ml_inference.py)
    <version>/vocab.json              vocabulary learned from the training set
    <version>/config.json             hyperparameters, best epoch, train/val metrics, timing
    <version>/history.csv             per-epoch Keras metrics
    <version>/history_tenth_epoch.csv metrics every tenth of an epoch (for the training curve)
    <version>/training_curves.png     train vs val loss, accuracy, AUC, precision, recall, F1
    ml_train_results.txt              hyperparameter table (train and val only) + chosen version
    ml_summary.json                   same, machine readable; ml_inference.py reads best_version
"""
import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                     # save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np
import keras
from keras import layers

DATA = Path(__file__).resolve().parents[2] / "data"
TRAIN_DATA = DATA / "train.csv"
VAL_DATA = DATA / "val.csv"
OUT = DATA / "results" / "ml"

SEED = 211
FIXED = {
    "VOCAB_SIZE": 20000,      # max vocabulary (learned from train only)
    "SEQ_LEN": 128,           # tokens per message (longer cut, shorter padded)
    "EMBED_DIM": 128,
    "dropout": 0.3,
    "batch_size": 64,
    "learning_rate": 1e-3,    # Adam
    "max_epochs": 10,
}
PATIENCE = 3
VERSIONS = {                  # the tuned hyperparameter
    "v1": {"lstm_units": 32},
    "v2": {"lstm_units": 64},
    "v3": {"lstm_units": 128},
}
TUNED = "lstm_units"


def load_data(path):
    """(texts, labels) with spam = 1, ham = 0."""
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels.append(1 if row["label"] == "spam" else 0)
            texts.append(row["text"])
    return texts, np.array(labels, dtype="float32")


def make_vectorizer(train_texts, cfg):
    """Word-level tokenizer adapted on the training texts only. No lower-casing or punctuation
    stripping (standardize=None), so casing like "FREE" and tokens like "£1000" are kept."""
    vectorizer = layers.TextVectorization(max_tokens=cfg["VOCAB_SIZE"], output_sequence_length=cfg["SEQ_LEN"],
                                          standardize=None)
    vectorizer.adapt(train_texts)
    return vectorizer


def build_model(cfg):
    inputs = keras.Input(shape=(cfg["SEQ_LEN"],), dtype="int64")
    h = layers.Embedding(input_dim=cfg["VOCAB_SIZE"], output_dim=cfg["EMBED_DIM"], mask_zero=True)(inputs)
    h = layers.Bidirectional(layers.LSTM(cfg["lstm_units"]))(h)
    h = layers.Dropout(cfg["dropout"])(h)
    outputs = layers.Dense(1, activation="sigmoid")(h)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(cfg["learning_rate"]),
        loss="binary_crossentropy",
        metrics=["accuracy", "AUC", "Precision", "Recall",
                 keras.metrics.F1Score(average="micro", threshold=0.5, name="f1")],
    )
    return model


def scores(y, probs):
    """Loss, accuracy, precision, recall, F1 at threshold 0.5 (spam = positive)."""
    probs = np.clip(probs, 1e-7, 1 - 1e-7)
    preds = (probs > 0.5).astype(int)
    tp = int(((preds == 1) & (y == 1)).sum())
    fp = int(((preds == 1) & (y == 0)).sum())
    fn = int(((preds == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "loss": float(-np.mean(y * np.log(probs) + (1 - y) * np.log(1 - probs))),
        "accuracy": float((preds == y).mean()),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
    }


class TenthEpochLogger(keras.callbacks.Callback):
    """Train and val metrics every tenth of an epoch, for a smooth training curve."""

    def __init__(self, train_x, train_y, val_x, val_y, steps_per_epoch, batch_size):
        super().__init__()
        self.train_x, self.train_y = train_x, train_y
        self.val_x, self.val_y = val_x, val_y
        self.steps = steps_per_epoch
        self.batch_size = batch_size
        self.auc = keras.metrics.AUC()
        self.points = {"epoch": []}
        for name in ["loss", "accuracy", "AUC", "precision", "recall", "f1"]:
            self.points[name] = []
            self.points["val_" + name] = []

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch
        self.tenths_done = 0

    def on_train_batch_end(self, batch, logs=None):
        tenths = (batch + 1) * 10 // self.steps
        if tenths == self.tenths_done:
            return
        self.tenths_done = tenths
        self.points["epoch"].append(round(self.epoch + tenths / 10, 1))
        for prefix, x, y in (("", self.train_x, self.train_y), ("val_", self.val_x, self.val_y)):
            probs = self.model.predict(x, batch_size=self.batch_size, verbose=0).ravel()
            s = scores(y, probs)
            self.auc.reset_state()
            self.auc.update_state(y, probs)
            s["AUC"] = float(self.auc.result())
            for name, value in s.items():
                self.points[prefix + name].append(value)


def write_rows(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def plot_history(points, best_epoch, title, path):
    panels = [("loss", "Loss (binary cross-entropy)"), ("accuracy", "Accuracy"), ("AUC", "AUC"),
              ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1 score")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (key, name) in zip(axes.ravel(), panels):
        ax.plot(points["epoch"], points[key], label="train", color="#1f77b4", linestyle="-")
        ax.plot(points["epoch"], points["val_" + key], label="validation", color="#ff7f0e", linestyle="--")
        ax.axvline(best_epoch, color="grey", linestyle=":", label=f"kept (epoch {best_epoch})")
        ax.set_title(name)
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_version(version, train_texts, train_y, val_texts, val_y):
    cfg = {**FIXED, **VERSIONS[version]}
    out = OUT / version
    out.mkdir(parents=True, exist_ok=True)
    keras.utils.set_random_seed(SEED)

    vectorizer = make_vectorizer(train_texts, cfg)
    train_x, val_x = vectorizer(train_texts), vectorizer(val_texts)
    model = build_model(cfg)
    steps = int(np.ceil(len(train_y) / cfg["batch_size"]))
    tenth = TenthEpochLogger(train_x, train_y, val_x, val_y, steps, cfg["batch_size"])

    print(f"\n===== Training {version}: {TUNED} = {cfg[TUNED]} =====")
    start = time.perf_counter()
    history = model.fit(
        train_x, train_y.reshape(-1, 1),
        validation_data=(val_x, val_y.reshape(-1, 1)),
        batch_size=cfg["batch_size"], epochs=cfg["max_epochs"], verbose=2,
        callbacks=[tenth,
                   keras.callbacks.ModelCheckpoint(out / "model.keras", monitor="val_loss", save_best_only=True),
                   keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE)],
    )
    train_seconds = time.perf_counter() - start

    hist = {k: [float(x) for x in v] for k, v in history.history.items()}
    best_epoch = int(np.argmin(hist["val_loss"])) + 1
    best = keras.models.load_model(out / "model.keras")
    train_scores = scores(train_y, best.predict(train_x, verbose=0).ravel())
    val_scores = scores(val_y, best.predict(val_x, verbose=0).ravel())

    with open(out / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vectorizer.get_vocabulary(), f)
    write_rows(out / "history.csv", ["epoch"] + list(hist),
               [[i + 1] + [hist[k][i] for k in hist] for i in range(len(hist["loss"]))])
    write_rows(out / "history_tenth_epoch.csv", list(tenth.points), zip(*tenth.points.values()))
    plot_history(tenth.points, best_epoch, f"BiLSTM {version} ({TUNED} = {cfg[TUNED]}): train vs validation",
                 out / "training_curves.png")

    info = {"version": version, "tuned": TUNED, **cfg, "patience": PATIENCE, "seed": SEED,
            "epochs_run": len(hist["loss"]), "best_epoch": best_epoch,
            "parameters": int(best.count_params()), "train_seconds": round(train_seconds, 1),
            "train": train_scores, "val": val_scores,
            "trained": f"{datetime.now():%Y-%m-%d %H:%M}"}
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    return info


def summarize():
    """Hyperparameter table over every trained version (train and validation only)."""
    infos = []
    for version in VERSIONS:
        path = OUT / version / "config.json"
        if path.exists():
            infos.append(json.loads(path.read_text(encoding="utf-8")))
    best = max(infos, key=lambda i: (round(i["val"]["f1"], 4), -i["val"]["loss"]))

    lines = [f"Deep learning hyperparameter search: {TUNED} (everything else fixed). Train and validation only.",
             "Fixed: " + ", ".join(f"{k}={v}" for k, v in FIXED.items()) + f", early-stopping patience={PATIENCE}",
             f"Training set n={len(load_data(TRAIN_DATA)[1])}, validation set n={len(load_data(VAL_DATA)[1])}. "
             "Metrics are for the kept (lowest validation loss) epoch, threshold 0.5, spam = positive.",
             "",
             f"{'Version':<8}{TUNED:>11}{'params':>10}{'best ep':>8}{'epochs':>7}{'time s':>8}"
             f"{'tr loss':>9}{'tr acc':>8}{'tr F1':>8}{'val loss':>9}{'val acc':>8}{'val P':>8}{'val R':>8}{'val F1':>8}"]
    for i in infos:
        t, v = i["train"], i["val"]
        lines.append(f"{i['version']:<8}{i[TUNED]:>11}{i['parameters']:>10}{i['best_epoch']:>8}{i['epochs_run']:>7}"
                     f"{i['train_seconds']:>8.0f}{t['loss']:>9.4f}{t['accuracy']:>8.4f}{t['f1']:>8.4f}"
                     f"{v['loss']:>9.4f}{v['accuracy']:>8.4f}{v['precision']:>8.4f}{v['recall']:>8.4f}{v['f1']:>8.4f}")
    lines += ["", f"Chosen by validation F1 (ties: lower validation loss): {best['version']} "
              f"({TUNED} = {best[TUNED]}, val F1 = {best['val']['f1']:.4f})"]

    text = "\n".join(lines) + "\n"
    (OUT / "ml_train_results.txt").write_text(text, encoding="utf-8")
    with open(OUT / "ml_summary.json", "w", encoding="utf-8") as f:
        json.dump({"best_version": best["version"], "selected_by": "validation F1",
                   "versions": {i["version"]: i for i in infos}}, f, indent=2)
    print("\n" + text)
    print(f"Wrote {OUT / 'ml_train_results.txt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=list(VERSIONS), help="train only this version (default: all)")
    args = ap.parse_args()

    train_texts, train_y = load_data(TRAIN_DATA)
    val_texts, val_y = load_data(VAL_DATA)
    for version in ([args.version] if args.version else VERSIONS):
        train_version(version, train_texts, train_y, val_texts, val_y)
    summarize()


if __name__ == "__main__":
    main()
