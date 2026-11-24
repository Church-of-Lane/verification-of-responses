"""Run the chosen prompt (v3 from llm_harness.py) on the test set.

    python llm_inference.py                 -> full test set (ground_truth.csv):
                                               writes data/llm_eval.csv and llm_final_results.txt
    python llm_inference.py sample FILE.csv -> predict every message in FILE.csv (label,text)

The prompt is only run ONCE on the test set. Labels are not used for predicting,
only afterwards to compute the final metrics.
"""
import csv
import json
import sys
import time
from pathlib import Path

import ollama

DATA = Path(__file__).resolve().parent.parent.parent / "data"
TEST_DATA = DATA / "ground_truth.csv"
HUMAN_DATA = DATA / "human.csv"                       # human evaluation subset (part of the test set)
LLM_EVAL = DATA / "llm_eval.csv"                      # predictions, same format as symbolic_eval.csv
SAVE = DATA.parent / "eval" / "test_harness"          # raw responses go here as v3_test.jsonl
RESULTS_FILE = Path(__file__).resolve().parent / "llm_final_results.txt"

MODEL = "gemma4:e4b"
VERSION = "v3"

# copied unchanged from llm_harness.py, PROMPTS["v3"]
PROMPT = """
    <task>
    Classify the text below, which is different type of messages into spam and ham;
    </task>

    <labels>
    spam: unsolicited messages trying to get money, personal details, clicks or replies,
          such as prize or lottery claims, scams, phishing, fake account warnings and
          promotional or premium-rate offers
    ham: normal messages between people or from services the person actually uses,
         including casual texts with slang or abbreviations
    </labels>

    <examples>
    <example_1>
    Good afternoon, my love ! Any job prospects ? Are you missing me ? What do you do ? Are you being lazy and bleak, hmmm ? Or happy and filled with my love ?
    Answer: ham
    </example_1>

    <example_2>
    u ingest a secret admirer who is looking 2 make contact with u-find out who they r*reveal who cerebrate ur so special-call on 0905809458
    Answer: spam
    </example_2>

    <example_3>
    Please protect yourself from e-threats. YES bank never asks for sensitive information like Passwords,ATM/SMS PIN thru email. Never share your password with anybody.
    Answer: ham
    </example_3>

    <example_4>
    dear customer your pyatm wallet has constitute booked and hold your amount please complete your kyc contact customer care 6299257179
    Answer: spam
    </example_4>
    </examples>

    <message>
    {text}
    </message>

    Answer with exactly one of the labels.
    """

LABELS = ["spam", "ham"]

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": LABELS}},
    "required": ["answer"],
}

OPTIONS = {
    "temperature": 0,
    "seed": 0,
    "num_ctx": 8192,
}


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check_ollama():
    """Stop with a clear message if the Ollama server isn't running or the model is missing."""
    try:
        names = [m.model for m in ollama.list().models]
    except Exception as e:
        sys.exit(f"Can't reach Ollama ({e}). Start the Ollama app (or run 'ollama serve') and try again.")
    if MODEL not in names:
        sys.exit(f"Model {MODEL} not found. Run: ollama pull {MODEL}")


def predict(message):
    """Fill one message into the prompt, ask the model, parse the answer (None = invalid)."""
    start = time.perf_counter()
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": PROMPT.replace("{text}", message)}],
        format=SCHEMA,
        options=OPTIONS,
        think=False,
    )
    seconds = time.perf_counter() - start
    try:
        answer = json.loads(response.message.content)["answer"]
    except (json.JSONDecodeError, KeyError, TypeError):
        answer = None
    return (answer if answer in LABELS else None), response, seconds


def get_setup():
    """Everything that affects the outputs. If any of it changes, the run starts over."""
    return {"model": MODEL, "version": VERSION, "options": OPTIONS, "schema": SCHEMA,
            "prompt": PROMPT, "think": False}


def load_done(path, setup):
    """Responses already saved for this exact setup, so a stopped run can continue."""
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    if lines and lines[0] == setup:
        return lines[1:]
    return []


def run_test(rows):
    """Predict every test message, saving each response to v3_test.jsonl as it goes."""
    path = SAVE / f"{VERSION}_test.jsonl"
    setup = get_setup()
    done = load_done(path, setup)
    ids = [row["id"] for row in rows]
    if [r["id"] for r in done] != ids[:len(done)]:
        done = []                                    # saved file doesn't match these rows
    if not done:
        SAVE.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(setup) + "\n")
    if len(done) == len(rows):
        print(f"All {len(rows)} test predictions already saved in {path.name}, reusing them")
        return done
    if done:
        print(f"Continuing from message {len(done) + 1} (found {len(done)} saved in {path.name})")

    # Look before you run: the exact prompt for the first message
    print(f"\n===== {VERSION}: exact prompt for {rows[0]['id']} =====")
    print(PROMPT.replace("{text}", rows[0]["text"]))
    print("=====")

    results = list(done)
    start = time.perf_counter()
    with open(path, "a", encoding="utf-8") as f:
        for i, row in enumerate(rows[len(done):], start=len(done) + 1):
            answer, response, seconds = predict(row["text"])     # only the text is sent
            record = {
                "id": row["id"],
                "prediction": answer,                            # None = invalid answer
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


def write_llm_eval(rows, results):
    """Same format and order as ground_truth.csv / symbolic_eval.csv: label,text.
    Invalid answers are written as INVALID and must count as wrong in eval.py."""
    with open(LLM_EVAL, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "text"])
        for row, r in zip(rows, results):
            writer.writerow([r["prediction"] or "INVALID", row["text"]])
    print(f"\nWrote {len(results)} predictions to {LLM_EVAL}")


def metrics_text(title, labels, preds, seconds, tokens):
    """Lab 5 metrics with spam as the positive class. Invalid answers count as wrong."""
    TP = sum(l == "spam" and p == "spam" for l, p in zip(labels, preds))
    TN = sum(l == "ham" and p == "ham" for l, p in zip(labels, preds))
    FP = sum(l == "ham" and p == "spam" for l, p in zip(labels, preds))
    FN = sum(l == "spam" and p == "ham" for l, p in zip(labels, preds))
    invalid = sum(p is None for p in preds)
    n = len(labels)

    def div(a, b): return a / b if b else 0.0
    precision, recall = div(TP, TP + FP), div(TP, TP + FN)
    specificity = div(TN, TN + FP)
    lines = [
        f"===== {title}: {n} messages (spam: {labels.count('spam')}, ham: {labels.count('ham')}) =====",
        f"{'':>13}{'pred spam':>11}{'pred ham':>10}",
        f"{'actual spam':>13}{TP:>11}{FN:>10}",
        f"{'actual ham':>13}{FP:>11}{TN:>10}",
        f"Accuracy          : {div(TP + TN, n):.4f}   (invalid answers count as wrong)",
        f"Precision         : {precision:.4f}",
        f"Recall            : {recall:.4f}",
        f"F1 score          : {div(2 * precision * recall, precision + recall):.4f}",
        f"Specificity       : {specificity:.4f}",
        f"Balanced accuracy : {(recall + specificity) / 2:.4f}",
        f"Invalid           : {invalid}",
        f"Time              : {sum(seconds) / n:.2f} s per message",
        f"Prompt            : {sum(tokens) / n:.0f} tokens on average (num_ctx = {OPTIONS['num_ctx']})",
    ]
    return "\n".join(lines)


def final_evaluation(rows, results):
    """Metrics on the full test set and on the human evaluation subset, printed and saved."""
    human_texts = {r["text"] for r in read_csv(HUMAN_DATA)}
    full = [(row, r) for row, r in zip(rows, results)]
    human = [(row, r) for row, r in full if row["text"] in human_texts]

    blocks = [f"Model: {MODEL}   Prompt: {VERSION}   Run: {time.strftime('%Y-%m-%d %H:%M:%S')}"]
    for title, pairs in [("Full test set", full), ("Human evaluation subset", human)]:
        blocks.append(metrics_text(
            title,
            [row["label"] for row, _ in pairs],
            [r["prediction"] for _, r in pairs],
            [r["seconds"] for _, r in pairs],
            [r["prompt_tokens"] for _, r in pairs],
        ))
    text = "\n\n".join(blocks) + "\n"
    print("\n" + text)
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved final evaluation to {RESULTS_FILE}")


def predict_sample(path):
    """Predict each message in a small CSV (e.g. the one-row test sample)."""
    for row in read_csv(path):
        answer, _, seconds = predict(row["text"])
        print(f"{answer or 'INVALID':<7} ({seconds:.1f} s)  {row['text']}")


if __name__ == "__main__":
    check_ollama()
    if len(sys.argv) == 3 and sys.argv[1] == "sample":
        predict_sample(sys.argv[2])
    elif len(sys.argv) == 1:
        rows = read_csv(TEST_DATA)
        for i, row in enumerate(rows):
            row["id"] = f"test_{i}"
        results = run_test(rows)
        write_llm_eval(rows, results)
        final_evaluation(rows, results)
    else:
        sys.exit(__doc__)
