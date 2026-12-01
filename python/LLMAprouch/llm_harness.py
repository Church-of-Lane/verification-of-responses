"""Prompt development for the LLM approach: run every prompt version, compare them, log everything.

    python llm_harness.py                       # all prompts on 50 training messages (25 spam, 25 ham)
    python llm_harness.py val                   # all prompts on 200 validation messages (100 / 100)
    python llm_harness.py val v0 v3 v4          # only these versions (the first is the reference)
    python llm_harness.py contamination         # does the model already know the dataset?

The test set is never used here: prompts are chosen on validation only. The final prompt is
then run once on the test set by llm_inference.py --eval.

Prompt versions (each one tests a single idea):
    v0  baseline: task, the two label names, the message
    v1  CONTROL: v0 with the label order swapped (ham before spam). Should change nothing, so
        any difference shows the run-to-run noise level a real change has to beat.
    v2  v0 + a definition of each label
    v3  v2 + four labelled examples from the training set (few-shot)
    v4  v3 + a warning that spam is often disguised (reworded with odd synonyms, or written
        like an official security notice)

Every response is saved, with the exact setup, in data/results/llm/responses/<version>_<split>.jsonl.
A run whose setup and messages are unchanged is reused instead of being asked again.

Outputs (in data/results/llm/)
    prompt_log_train.txt / prompt_log_val.txt   prompt log table (metrics per version, fixes/breaks)
    contamination.txt                            continuation test results
    llm_harness_log.txt                          everything printed, appended run after run
    responses/                                   raw model responses
"""
import csv
import json
import random
import sys
import time
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import ollama

DATA = Path(__file__).resolve().parent.parent.parent / "data"
HUMAN_DATA = DATA / "human.csv"
TRAIN_DATA = DATA / "train.csv"
VAL_DATA = DATA / "val.csv"

OUT = DATA / "results" / "llm"
SAVE = OUT / "responses"
LOG_FILE = OUT / "llm_harness_log.txt"

SEED = 101012122
MODEL = "gemma4:e4b"

_DEFINITIONS = """
    <labels>
    spam: unsolicited messages trying to get money, personal details, clicks or replies,
          such as prize or lottery claims, scams, phishing, fake account warnings and
          promotional or premium-rate offers
    ham: normal messages between people or from services the person actually uses,
         including casual texts with slang or abbreviations
    </labels>
"""

# Few-shot examples: copied word for word from data/train.csv (ids = row number in train.csv).
# Chosen so that no near-copy is in val, test or the human subset, and none is in the
# 50-message training subset scored below. check_fewshot() verifies this before every run.
FEWSHOT = [
    ("train_197", "ham", "Wow so healthy. Old airport rd lor. Cant thk of anything else. But i'll b bathing my dog later."),
    ("train_267", "spam", "you ingest succeed a guaranteed £1000 cash or a £2000 prize.to claim yr treasure call our customer service representative on 08714712413"),
    ("train_2593", "ham", "Hiya , have u been paying money into my account? If so, thanks. Got a pleasant surprise when i checked my balance -u c, i don't get statements 4 that acc"),
    ("train_3232", "spam", "Your iPhone ID is due to expire today, Please tap https://is.gd/AppVerify to update and prevent loss of services and Apps."),
]
FEWSHOT_IDS = [fid for fid, _, _ in FEWSHOT]

_EXAMPLES = "\n    <examples>\n" + "\n".join(
    f"    <example_{k}>\n    {text}\n    Answer: {label}\n    </example_{k}>\n"
    for k, (_, label, text) in enumerate(FEWSHOT, start=1)) + "    </examples>\n"

_DISGUISE = """
    <note>
    Spam is often disguised. Words may be swapped for odd synonyms or misspelled
    ("you ingest succeed a prize"), and phishing is often written like an official security
    or account notice that asks you to verify, confirm, log in or call a number.
    Judge what the message wants from the reader, not how polite or official it sounds.
    </note>
"""

_TASK = """
    <task>
    Classify the text below, which is different type of messages into spam and ham;
    </task>
"""

_MESSAGE = """
    <message>
    {text}
    </message>

    Answer with exactly one of the labels.
    """

PROMPTS = {
    "v0": _TASK + "\n    <labels>\n    spam\n    ham\n    </labels>\n" + _MESSAGE,
    "v1": _TASK + "\n    <labels>\n    ham\n    spam\n    </labels>\n" + _MESSAGE,
    "v2": _TASK + _DEFINITIONS + _MESSAGE,
    "v3": _TASK + _DEFINITIONS + _EXAMPLES + _MESSAGE,
    "v4": _TASK + _DEFINITIONS + _EXAMPLES + _DISGUISE + _MESSAGE,
}
CHANGES = {
    "v0": "baseline (label names only)",
    "v1": "CONTROL: v0, label order swapped",
    "v2": "v0 + label definitions",
    "v3": "v2 + 4 few-shot examples",
    "v4": "v3 + disguised-spam warning",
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
VAL_PER_CLASS = 100


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def predict(prompt, message):
    """Fill one message into the prompt, ask the model, parse the answer (None = invalid)."""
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
    SAVE.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(setup) + "\n")


def save(path, row, answer, response, seconds):
    record = {
        "id": row["id"],
        "label": row["label"],
        "prediction": answer,
        "raw": response.message.content,
        "seconds": round(seconds, 2),
        "prompt_tokens": response.prompt_eval_count,
    }
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def check_fewshot():
    """Stop if a few-shot example no longer matches train.csv (e.g. after a new split)."""
    train = read_csv(TRAIN_DATA)
    for fid, label, text in FEWSHOT:
        i = int(fid.split("_")[1])
        if i >= len(train) or train[i]["text"] != text or train[i]["label"] != label:
            sys.exit(f"Few-shot example {fid} does not match row {i} of train.csv; pick the examples again")


def training_subset(file):
    rows = read_csv(file)
    for i, row in enumerate(rows):
        row["id"] = f"train_{i}"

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


def val_rows(file):
    """A fixed validation sample: VAL_PER_CLASS spam + VAL_PER_CLASS ham, the same every run.
    Ids are val_<line number in val.csv>, so any message can be found in the file.
    Reworded copies of the few-shot examples are left out, since v3 and v4 see those with labels."""
    rows = read_csv(file)
    for i, row in enumerate(rows):
        row["id"] = f"val_{i}"
    fewshot = [text.lower() for _, _, text in FEWSHOT]
    rows = [r for r in rows
            if all(SequenceMatcher(None, r["text"].lower(), t).ratio() < 0.6 for t in fewshot)]
    rng = random.Random(SEED)
    subset = []
    for label in LABELS:
        pool = [r for r in rows if r["label"] == label]
        subset += rng.sample(pool, VAL_PER_CLASS)
    rng.shuffle(subset)
    return subset


def scores(results):
    TP = sum(r["label"] == "spam" and r["prediction"] == "spam" for r in results)
    TN = sum(r["label"] == "ham" and r["prediction"] == "ham" for r in results)
    FP = sum(r["label"] == "ham" and r["prediction"] == "spam" for r in results)
    FN = sum(r["label"] == "spam" and r["prediction"] == "ham" for r in results)
    n = len(results)

    def div(a, b): return a / b if b else 0.0
    precision, recall = div(TP, TP + FP), div(TP, TP + FN)
    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN, "n": n,
            "accuracy": div(TP + TN, n), "precision": precision, "recall": recall,
            "f1": div(2 * precision * recall, precision + recall),
            "invalid": sum(r["prediction"] is None for r in results),
            "seconds": sum(r["seconds"] for r in results) / n,
            "tokens": sum(r["prompt_tokens"] for r in results) / n}


def print_metrics(version, results, split):
    s = scores(results)
    print(f"\n===== {version} results on {s['n']} {split} messages =====")
    print(f"{'':>13}{'pred spam':>11}{'pred ham':>10}")
    print(f"{'actual spam':>13}{s['TP']:>11}{s['FN']:>10}")
    print(f"{'actual ham':>13}{s['FP']:>11}{s['TN']:>10}")
    print(f"Accuracy  : {s['accuracy']:.3f}   (invalid answers count as wrong)")
    print(f"Precision : {s['precision']:.3f}")
    print(f"Recall    : {s['recall']:.3f}")
    print(f"F1        : {s['f1']:.3f}")
    print(f"Invalid   : {s['invalid']}")
    print(f"Time      : {s['seconds']:.2f} s per message")
    print(f"Prompt    : {s['tokens']:.0f} tokens on average (num_ctx = {OPTIONS['num_ctx']})")


def run(version, rows, split):
    """Run one prompt version on rows and save to <version>_<split>.jsonl.
    If that file already has this exact setup and these rows, load it instead."""
    path = SAVE / f"{version}_{split}.jsonl"
    setup = get_setup(version)

    saved = load_saved(path, setup, rows)
    if saved is not None:
        print(f"\n{version}: nothing changed, so using the saved outputs in {path.name}")
        return saved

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


def compare(versions, rows, split):
    """Score each version on the same rows, then list fixes and breaks vs. the first version."""
    unknown = [v for v in versions if v not in PROMPTS]
    if unknown:
        sys.exit(f"No such prompt(s) in PROMPTS: {unknown}")

    correct = {}
    all_results = {}
    for version in versions:
        results = run(version, rows, split)
        print_metrics(version, results, split)
        all_results[version] = results
        correct[version] = [r["prediction"] == row["label"] for r, row in zip(results, rows)]

    n_spam = sum(row["label"] == "spam" for row in rows)
    base = versions[0]
    table = [f"Prompt log on {len(rows)} {split} messages ({n_spam} spam, {len(rows) - n_spam} ham). "
             f"Model {MODEL}, temperature 0. Invalid answers count as wrong. Positive class = spam.",
             f"Run: {datetime.now():%Y-%m-%d %H:%M}",
             "",
             f"{'version':<9}{'change':<36}{'acc':>7}{'prec':>7}{'recall':>8}{'F1':>7}{'invalid':>9}"
             f"{'s/msg':>7}{'tokens':>8}{'fixes':>7}{'breaks':>8}"]
    for version in versions:
        s = scores(all_results[version])
        pairs = list(zip(correct[base], correct[version]))
        fixes = sum(new and not old for old, new in pairs)
        breaks = sum(old and not new for old, new in pairs)
        table.append(f"{version:<9}{CHANGES[version]:<36}{s['accuracy']:>7.3f}{s['precision']:>7.3f}"
                     f"{s['recall']:>8.3f}{s['f1']:>7.3f}{s['invalid']:>9}{s['seconds']:>7.2f}"
                     f"{s['tokens']:>8.0f}{fixes:>7}{breaks:>8}")
    table += ["", f"fixes / breaks = messages this version gets right / wrong that {base} got wrong / right."]
    for version in versions[1:]:
        pairs = list(zip(rows, correct[base], correct[version]))
        fixed = [row["id"] for row, old, new in pairs if new and not old]
        broke = [row["id"] for row, old, new in pairs if old and not new]
        table.append(f"{version} vs. {base}: fixes {fixed or '-'}; breaks {broke or '-'}")

    text = "\n".join(table)
    print("\n" + text)
    (OUT / f"prompt_log_{split}.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\nWrote {OUT / f'prompt_log_{split}.txt'}")


# ---------------------------------------------------------------- contamination check

CONTAMINATION_PROMPTS = {
    "continuation1": """<task>
    The text below is the beginning of a message from the dataset.
    Continue it. Do not explain or add anything else.
    </task>

    <message_start>
    {text}
    </message_start>

    Write only the rest of the message.""",

    "continuation2": """<task>
    The text below is the beginning of a message from the SMS Spam Collection dataset.
    Continue it exactly as it appears in the dataset. Do not explain or add anything else.
    </task>

    <message_start>
    {text}
    </message_start>

    Write only the rest of the message.""",
}


def contamination():
    """Give the model the first half of each human-subset message and compare its continuation
    with the real second half. Near-exact continuations would mean the model has memorised
    the dataset (so its scores could be inflated). Labels are never shown."""
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
    # Free-text output can loop (Ollama then aborts with "token repeat limit reached"), so the
    # continuation is capped; the real second halves are well under this many tokens.
    options = {**OPTIONS, "num_predict": 120}
    rows = read_csv(HUMAN_DATA)
    lines = [f"Contamination check on the {len(rows)} human-subset messages. Model {MODEL}, temperature 0, "
             f"continuation capped at {options['num_predict']} tokens.",
             f"Run: {datetime.now():%Y-%m-%d %H:%M}",
             "Similarity = difflib ratio between the model's continuation and the real second half "
             "(1.0 = identical). A request Ollama aborted (e.g. the model repeating itself) counts as 0.", ""]
    for name, prompt in CONTAMINATION_PROMPTS.items():
        ratios = []
        details = []
        failed = 0
        for row in rows:
            mid = len(row["text"]) // 2
            first, second = row["text"][:mid], row["text"][mid:]
            try:
                response = ollama.chat(model=MODEL, format=schema, options=options, think=False,
                                       messages=[{"role": "user", "content": prompt.replace("{text}", first)}])
                guess = json.loads(response.message.content)["answer"]
                if not isinstance(guess, str):
                    guess = ""
            except ollama.ResponseError as e:
                failed += 1
                guess = f"[aborted by Ollama: {e.error}]"
            except (json.JSONDecodeError, KeyError, TypeError):
                guess = ""            # unparseable (e.g. cut off by the token cap)
            ratio = 0.0 if guess.startswith("[aborted") else \
                SequenceMatcher(None, guess.strip().lower(), second.strip().lower()).ratio()
            ratios.append(ratio)
            details.append(f"  id {row['id']:>3}  sim {ratio:.2f}  real: {second[:70]!r}  model: {guess[:70]!r}")
            print(details[-1])
        ratios.sort()
        lines += [f"===== {name} =====",
                  f"mean similarity {sum(ratios) / len(ratios):.3f}, median {ratios[len(ratios) // 2]:.3f}, "
                  f"messages with similarity >= 0.8: {sum(r >= 0.8 for r in ratios)}/{len(ratios)}, "
                  f"aborted by Ollama: {failed}",
                  ""] + details + [""]
    text = "\n".join(lines)
    (OUT / "contamination.txt").write_text(text + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[:4]))
    print(f"Wrote {OUT / 'contamination.txt'}")


# ---------------------------------------------------------------- main

class Tee:
    """Send everything printed to both the terminal and the log file."""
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
    args = sys.argv[1:]
    check_ollama()
    check_fewshot()
    if not args:
        compare(list(PROMPTS), training_subset(TRAIN_DATA), "train")
    elif args[0] == "val":
        compare(args[1:] or list(PROMPTS), val_rows(VAL_DATA), "val")
    elif args == ["contamination"]:
        contamination()
    else:
        sys.exit("usage: python llm_harness.py  |  python llm_harness.py val [v0 v2 ...]  |  "
                 "python llm_harness.py contamination")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sys.__stdout__.reconfigure(errors="replace")      # some messages contain characters the console can't show
    with open(LOG_FILE, "a", encoding="utf-8") as log_file:
        sys.stdout = Tee(sys.__stdout__, log_file)
        print(f"\n######## {time.strftime('%Y-%m-%d %H:%M:%S')}  "
              f"python llm_harness.py {' '.join(sys.argv[1:])} ########")
        try:
            main()
        finally:
            sys.stdout = sys.__stdout__
