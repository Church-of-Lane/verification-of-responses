"""Inference for the LLM approach with the final prompt.

    python llm_inference.py                   # predicts the message in data/sample.csv
    python llm_inference.py "some text"       # predicts the given text
    python llm_inference.py --eval            # full test set + human subset (about 7 minutes)
    python llm_inference.py --prompt v4 ...   # use another prompt version than FINAL_VERSION

The prompts, model and settings are the ones in llm_harness.py, so what is evaluated here is
exactly what was developed there. FINAL_VERSION is the prompt chosen on the validation set
(see data/results/llm/prompt_log_val.txt) - set it after running the harness.

--eval saves every response as it goes (data/results/llm/responses/<version>_test.jsonl), so a
stopped run continues where it left off. It writes (in data/results/)
    llm_eval.csv          label,text   predictions for the full test set, same order as
                          ground_truth.csv; unparseable answers are written as INVALID (= wrong)
    llm/llm_results.txt   metrics with 95% intervals, confusion matrices, timing, example mistakes
"""
import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

from llm_harness import MODEL, OPTIONS, PROMPTS, SAVE, check_ollama, predict, read_csv

FINAL_VERSION = "v3"          # set to the version that wins on validation

DATA = Path(__file__).resolve().parent.parent.parent / "data"
RESULTS = DATA / "results"
OUT = RESULTS / "llm"
TEST_DATA = DATA / "ground_truth.csv"
HUMAN_DATA = DATA / "human.csv"
SAMPLE_PATH = DATA / "sample.csv"
LLM_EVAL = RESULTS / "llm_eval.csv"
N_EXAMPLES = 5
SEED = 211


def get_setup(version):
    """Everything that affects the outputs. If any of it changes, the run starts over."""
    return {"model": MODEL, "version": version, "options": OPTIONS, "prompt": PROMPTS[version], "think": False}


def load_done(path, setup):
    """Responses already saved for this exact setup, so a stopped run can continue."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    if lines and lines[0] == setup:
        return lines[1:]
    return []


def run_test(version, rows):
    """Predict every test message, saving each response as it goes."""
    path = SAVE / f"{version}_test.jsonl"
    setup = get_setup(version)
    done = load_done(path, setup)
    ids = [row["id"] for row in rows]
    if [r["id"] for r in done] != ids[:len(done)]:
        done = []
    if not done:
        SAVE.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(setup) + "\n")
    if len(done) == len(rows):
        print(f"All {len(rows)} test predictions already saved in {path.name}, reusing them")
        return done
    if done:
        print(f"Continuing from message {len(done) + 1} (found {len(done)} saved in {path.name})")

    print(f"\n===== {version}: exact prompt for {rows[0]['id']} =====")
    print(PROMPTS[version].replace("{text}", rows[0]["text"]))
    print("=====")

    results = list(done)
    start = time.perf_counter()
    with open(path, "a", encoding="utf-8") as f:
        for i, row in enumerate(rows[len(done):], start=len(done) + 1):
            answer, response, seconds = predict(PROMPTS[version], row["text"])
            record = {
                "id": row["id"],
                "prediction": answer,
                "raw": response.message.content,
                "seconds": round(seconds, 2),
                "prompt_tokens": response.prompt_eval_count,
            }
            f.write(json.dumps(record) + "\n")
            f.flush()
            results.append(record)
            if i % 50 == 0 or i == len(rows):
                elapsed = time.perf_counter() - start
                left = elapsed / (i - len(done)) * (len(rows) - i)
                print(f"{i}/{len(rows)} done  ({seconds:.1f} s last, ~{left / 60:.0f} min left)")
    return results


def report(title, labels, preds, records, metrics, wilson, bootstrap_f1):
    m = metrics(labels, preds)
    acc = wilson(m["TP"] + m["TN"], m["n"])
    rec = wilson(m["TP"], m["TP"] + m["FN"])
    spec = wilson(m["TN"], m["TN"] + m["FP"])
    f1 = bootstrap_f1(labels, preds)
    seconds = sum(r["seconds"] for r in records) / len(records)
    tokens = sum(r["prompt_tokens"] for r in records) / len(records)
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
            f"Invalid           : {m['invalid']}   (counted as wrong)",
            f"Time              : {seconds:.2f} s per message",
            f"Prompt            : {tokens:.0f} tokens on average (num_ctx = {OPTIONS['num_ctx']})",
            ""]


def examples(rows, preds):
    """A few random false positives and false negatives from the test set."""
    rng = random.Random(SEED)
    out = []
    for kind, true, pred in (("False positives (ham called spam)", "ham", "spam"),
                             ("False negatives (spam called ham)", "spam", "ham")):
        idx = [i for i, row in enumerate(rows) if row["label"] == true and preds[i] == pred]
        out.append(f"===== {kind}: {len(idx)} in total, {min(N_EXAMPLES, len(idx))} random examples =====")
        for i in sorted(rng.sample(idx, min(N_EXAMPLES, len(idx)))):
            out.append(f"  {rows[i]['text'][:160]}")
        out.append("")
    return out


def evaluate(version):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "algorithmicAprouch"))
    from eval import bootstrap_f1, metrics, wilson     # same metric code as the final evaluation
    tools = (metrics, wilson, bootstrap_f1)

    rows = read_csv(TEST_DATA)
    for i, row in enumerate(rows):
        row["id"] = f"test_{i}"
    results = run_test(version, rows)
    preds = [r["prediction"] or "INVALID" for r in results]

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(LLM_EVAL, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "text"])
        w.writerows(zip(preds, (row["text"] for row in rows)))

    human_texts = {r["text"] for r in read_csv(HUMAN_DATA)}
    human = [k for k, row in enumerate(rows) if row["text"] in human_texts]
    out = [f"LLM approach: {MODEL}, prompt {version}, temperature {OPTIONS['temperature']}. Positive class = spam.",
           f"Run: {datetime.now():%Y-%m-%d %H:%M}", ""]
    out += report("Test set", [row["label"] for row in rows], preds, results, *tools)
    out += report(f"Human subset ({len(human)} test messages)", [rows[k]["label"] for k in human],
                  [preds[k] for k in human], [results[k] for k in human], *tools)
    out += ["Example mistakes below are from the test set, for the failure analysis.", ""]
    out += examples(rows, preds)

    text = "\n".join(out)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "llm_results.txt").write_text(text + "\n", encoding="utf-8")
    sys.stdout.reconfigure(errors="replace")
    print("\n" + text)
    print(f"Wrote {LLM_EVAL} and {OUT / 'llm_results.txt'}")


def predict_one(version, text=None):
    """Print the prediction for the given text, or for the message in sample.csv."""
    truth = None
    if text is None:
        row = read_csv(SAMPLE_PATH)[0]
        text, truth = row["text"], row["label"]
    answer, _, seconds = predict(PROMPTS[version], text)
    print(f"Model     : {MODEL}, prompt {version}")
    print(f"Message   : {text}")
    print(f"Prediction: {answer or 'INVALID'}   ({seconds:.1f} s)")
    if truth is not None:
        print(f"True label: {truth}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="message to classify (default: data/sample.csv)")
    ap.add_argument("--eval", action="store_true", help="full test set + human subset")
    ap.add_argument("--prompt", default=FINAL_VERSION, choices=list(PROMPTS),
                    help=f"prompt version (default: {FINAL_VERSION})")
    args = ap.parse_args()
    check_ollama()
    if args.eval:
        evaluate(args.prompt)
    else:
        predict_one(args.prompt, " ".join(args.text) if args.text else None)
