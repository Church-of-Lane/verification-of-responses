import csv
import json
import random
import sys
import time
from pathlib import Path

import ollama

DATA = Path(__file__).resolve().parent.parent.parent / "data"
HUMAN_DATA = DATA / "human.csv"
TRAIN_DATA = DATA / "train.csv"
VAL_DATA = DATA / "val.csv"

SAVE = DATA.parent / "eval" / "test_harness"   # saved responses: <version>_<split>.jsonl
RESULTS_FILE = Path(__file__).resolve().parent / "results_mml.txt"   # everything printed is appended here

SEED = 101012122
MODEL = "gemma4:e4b"

PROMPTS = {
    "v0": """
    <task>
    Classify the text below, which is different type of messages into spam and ham;
    </task>

    <labels>
    spam
    ham
    </labels>

    <message>
    {text}
    </message>

    Answer with exactly one of the labels.
    """,

    # change: same as v0, but the labels are listed as ham, spam instead of spam, ham
    # hypothesis: this should not matter, so the score should barely move;
    "v1": """
    <task>
    Classify the text below, which is different type of messages into spam and ham;
    </task>

    <labels>
    ham
    spam
    </labels>

    <message>
    {text}
    </message>

    Answer with exactly one of the labels.
    """,

    # change: v0 plus a short definition of each label in <labels>
    # hypothesis: v0 never says what counts as spam, so the model has to guess what is spam and
    #             ham. Defining both labels should cut the errors in both directions
    "v2": """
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

    <message>
    {text}
    </message>

    Answer with exactly one of the labels.
    """,

    # change: v2 plus four few-shot examples from train.csv (2 ham, 2 spam)
    #         - train_207 (ham): affectionate personal text, the same style as train_115,
    #           v0's only error (a loving message marked as spam)
    #         - train_82  (spam): "secret admirer" spam that sounds personal and romantic
    #         (train_143 was dropped: a reworded copy of it, train_239, is in the scored subset)
    #         - train_418 (ham): a real bank security notice that mentions passwords
    #         - train_94  (spam): a fake wallet / KYC message posing as customer care
    # hypothesis: v2's definitions say where the line is, but the model still has to
    #             apply them to messages that look like the other class. Showing those
    #             look-alike cases should fix errors like train_115 without breaking
    #             others
    "v3": """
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
    """,
}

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
N_PER_CLASS = 25         
FEWSHOT_IDS = ["train_207", "train_82", "train_418", "train_94"]

def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def get_messages(path):
    data = read_csv(path)
    messages = []
    for row in data:
        messages.append(row["text"])
    return messages

def predict(prompt, message):
    start = time.perf_counter()
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt.replace("{text}", message)}],
        format=SCHEMA,
        options=OPTIONS,
        think=False
    )
    seconds = time.perf_counter() - start
    try:
        answer = json.loads(response.message.content)["answer"]
    except (json.JSONDecodeError, KeyError, TypeError):
        answer = None
    return (answer if answer in LABELS else None), response, seconds

def get_setup(version):
    """Everything that affects the outputs. If any of it changes, the run is redone."""
    return {"model": MODEL, "options": OPTIONS, "schema": SCHEMA,
            "prompt": PROMPTS[version], "think": False}

def load_saved(path, setup, rows):
    """Return the saved results if the file has exactly this setup and these rows, else None."""
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        lines = [json.loads(line) for line in f if line.strip()]
    if lines and lines[0] == setup and [r["id"] for r in lines[1:]] == [row["id"] for row in rows]:
        return lines[1:]
    return None

def start_file(path, setup):
    """Create (or overwrite) the results file; its first line records the setup."""
    SAVE.mkdir(parents=True, exist_ok=True)   # create the folder if it's missing
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(setup) + "\n")

def save(path, row, answer, response, seconds):
    record = {
        "id": row["id"],
        "label": row["label"],                      # the true answer
        "prediction": answer,                       # None = invalid answer
        "raw": response.message.content,            # the model's exact output text
        "seconds": round(seconds, 2),
        "prompt_tokens": response.prompt_eval_count,
    }
    with open(path, "a", encoding="utf-8") as f:   # add one line after the setup line
        f.write(json.dumps(record) + "\n")          # one JSON object per line
    return record

 

def training_subset(file):
    rows = read_csv(file)
    for i, row in enumerate(rows):
        row["id"] = f"train_{i}"        

    # sample from all rows so adding few-shot ids doesn't change which rows are picked
    # (keeps the subset the same as v0's saved run), then make sure none overlap
    rng = random.Random(SEED)
    subset = []
    for label in LABELS:
        pool = [r for r in rows if r["label"] == label]
        subset += rng.sample(pool, N_PER_CLASS)
    rng.shuffle(subset)
    overlap = [r["id"] for r in subset if r["id"] in FEWSHOT_IDS]
    if overlap:
        sys.exit(f"Few-shot examples {overlap} are in the scoring subset; pick other examples")
    return subset

def print_metrics(version, results, split):
    """Lab 5 metrics with spam as the positive class. Invalid answers count as wrong."""
    TP = sum(r["label"] == "spam" and r["prediction"] == "spam" for r in results)
    TN = sum(r["label"] == "ham" and r["prediction"] == "ham" for r in results)
    FP = sum(r["label"] == "ham" and r["prediction"] == "spam" for r in results)
    FN = sum(r["label"] == "spam" and r["prediction"] == "ham" for r in results)
    invalid = sum(r["prediction"] is None for r in results)
    n = len(results)

    def div(a, b): return a / b if b else 0.0
    precision, recall = div(TP, TP + FP), div(TP, TP + FN)

    print(f"\n===== {version} results on {n} {split} messages =====")
    print(f"{'':>13}{'pred spam':>11}{'pred ham':>10}")
    print(f"{'actual spam':>13}{TP:>11}{FN:>10}")
    print(f"{'actual ham':>13}{FP:>11}{TN:>10}")
    print(f"Accuracy  : {div(TP + TN, n):.3f}   (invalid answers count as wrong)")
    print(f"Precision : {precision:.3f}")
    print(f"Recall    : {recall:.3f}")
    print(f"F1        : {div(2 * precision * recall, precision + recall):.3f}")
    print(f"Invalid   : {invalid}")
    print(f"Time      : {sum(r['seconds'] for r in results) / n:.2f} s per message")
    print(f"Prompt    : {sum(r['prompt_tokens'] for r in results) / n:.0f} tokens on average "
          f"(num_ctx = {OPTIONS['num_ctx']})")


def run(version, rows, split):
    """Run one prompt version on rows and save to <version>_<split>.jsonl.
    If that file already has this exact setup and these rows, load it instead."""
    path = SAVE / f"{version}_{split}.jsonl"
    setup = get_setup(version)

    saved = load_saved(path, setup, rows)
    if saved is not None:
        print(f"\n{version}: nothing changed, so using the saved outputs in {path.name}")
        return saved

    # Look before you run: the exact prompt for the first message
    print(f"\n===== {version}: exact prompt for {rows[0]['id']} =====")
    print(PROMPTS[version].replace("{text}", rows[0]["text"]))
    print("=====")

    start_file(path, setup)
    results = []
    for row in rows:
        answer, response, seconds = predict(PROMPTS[version], row["text"])
        results.append(save(path, row, answer, response, seconds))
        mark = "ok" if answer == row["label"] else "WRONG"
        print(f"{row['id']}: {answer or 'INVALID':<7} true: {row['label']:<4}  {mark:<5} "
              f"({seconds:.1f} s, {response.prompt_eval_count} tokens)")
    print(f"Saved responses to {path}")
    return results


def val_rows(file):
    """Every validation message, with ids val_0, val_1, ... in file order."""
    rows = read_csv(file)
    for i, row in enumerate(rows):
        row["id"] = f"val_{i}"
    return rows


def compare(versions, rows, split):
    """Score each version on the same rows, then list fixes and breaks vs. the first version."""
    unknown = [v for v in versions if v not in PROMPTS]
    if unknown:
        sys.exit(f"No such prompt(s) in PROMPTS: {unknown}")

    correct = {}   # version -> [True/False for each row]
    for version in versions:
        results = run(version, rows, split)
        print_metrics(version, results, split)
        correct[version] = [r["prediction"] == row["label"] for r, row in zip(results, rows)]

    print(f"\n===== summary on {len(rows)} {split} messages =====")
    for version in versions:
        print(f"{version}: accuracy {sum(correct[version]) / len(rows):.3f}")

    # fixes = wrong in the base version, right now; breaks = right before, wrong now
    base = versions[0]
    for version in versions[1:]:
        pairs = list(zip(rows, correct[base], correct[version]))
        fixes = [row["id"] for row, old, new in pairs if new and not old]
        breaks = [row["id"] for row, old, new in pairs if old and not new]
        print(f"{version} vs. {base}: {len(fixes)} fixes {fixes or ''}, "
              f"{len(breaks)} breaks {breaks or ''}")


class Tee:
    """Send everything printed to both the terminal and the results file."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def check_ollama():
    """Stop with a clear message if the Ollama server isn't running or the model is missing."""
    try:
        names = [m.model for m in ollama.list().models]
    except Exception as e:
        sys.exit(f"Can't reach Ollama ({e}). Start the Ollama app (or run 'ollama serve') and try again.")
    if MODEL not in names:
        sys.exit(f"Model {MODEL} not found. Run: ollama pull {MODEL}")


def main():
    # python llm_harness.py              -> all versions on the training subset
    # python llm_harness.py val v0 v2    -> chosen versions on the validation set
    check_ollama()
    if len(sys.argv) == 1:
        compare(list(PROMPTS), training_subset(TRAIN_DATA), "train")
    elif len(sys.argv) >= 3 and sys.argv[1] == "val":
        compare(sys.argv[2:], val_rows(VAL_DATA), "val")
    else:
        sys.exit("usage: python llm_harness.py  |  python llm_harness.py val v0 v2 ...")


if __name__ == "__main__":
    with open(RESULTS_FILE, "a", encoding="utf-8") as results_file:
        sys.stdout = Tee(sys.__stdout__, results_file)
        print(f"\n######## {time.strftime('%Y-%m-%d %H:%M:%S')}  "
              f"python llm_harness.py {' '.join(sys.argv[1:])} ########")
        try:
            main()
        finally:
            sys.stdout = sys.__stdout__


