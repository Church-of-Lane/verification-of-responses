"""Build the train / val / test split and the human-evaluation subset.

    python data_prep.py            # refuses to overwrite an existing split
    python data_prep.py --force    # rebuild (this also replaces the blank human sheet!)

Steps
    1. Load the three sources, each in its own encoding, and merge them.
    2. Clean text: undo HTML entities, fix the Kaggle "å£" artifact, collapse whitespace.
    3. Drop exact duplicates (case and whitespace ignored). Texts that appear with both
       labels are ambiguous and are dropped entirely.
    4. Remove templates: messages whose word sets have Jaccard similarity >= 0.8 are
       near-duplicates (template copies that differ only in a greeting or a swapped word).
       Only the first message of each such group is kept, so every message in the final
       data is distinct and no copy of a test message can appear in training.
    5. Split 60 / 20 / 20, stratified by label, fixed seed.
    6. Draw 50 human-evaluation messages from the test set, stratified by label.

Outputs (in data/)
    train.csv, val.csv, ground_truth.csv     label,text           (ground_truth = test set)
    human.csv                                id,label,text        (true labels, 50 test messages)
    human_sheet.csv                          id,text,label        (label column blank: label blind)
    sample.csv                               label,text           (one test message for the inference scripts)
    prep_report.txt                          everything printed below
"""
import argparse
import csv
import html
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ORIGIN = ROOT / "data" / "OriginData"
OUT = ROOT / "data"

SMS_PATH = ORIGIN / "Text" / "spam.csv"
SMISHING_PATH = ORIGIN / "A Balanced Dataset for Spam and Smishing Detection" / "Dataset_10191.csv"
MAIL_PATH = ORIGIN / "Mail" / "phishing_legit_dataset_KD_10000.csv"

SEED = 211
JACCARD = 0.8
SPLITS = {"train": 0.6, "val": 0.2, "test": 0.2}
N_HUMAN = 50

REPORT = []


def say(line=""):
    print(line)
    REPORT.append(line)


# ---------------------------------------------------------------- 1. load

def load_sms():
    """UCI SMS Spam Collection (Kaggle copy). cp1252; some rows spill into extra columns."""
    with open(SMS_PATH, encoding="cp1252", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        return [(r[0], ",".join(x for x in r[1:] if x.strip())) for r in reader]


def load_smishing():
    """Balanced spam/smishing SMS dataset. UTF-8. 'smishing' counts as spam."""
    with open(SMISHING_PATH, encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        return [("spam" if r[0] in ("spam", "smishing") else "ham", r[1]) for r in reader]


def load_mail():
    """Phishing/legit email dataset. UTF-8. 1 = phishing (spam). Subject/Keywords lines removed."""
    rows = []
    with open(MAIL_PATH, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            text = re.sub(r"^Subject:.*\n", "", r["text"])
            text = re.sub(r"Keywords:.*\n?", "", text)
            rows.append(("spam" if r["label"] == "1" else "ham", text))
    return rows


# ---------------------------------------------------------------- 2-3. clean and dedupe

def clean(text):
    text = html.unescape(text)          # &lt;#&gt; -> <#>, &amp; -> &
    text = text.replace("å£", "£")      # Kaggle SMS artifact for the pound sign
    return " ".join(text.split())


def dedupe(rows):
    """Keep the first copy of each text; drop texts that occur with both labels."""
    by_key = defaultdict(list)
    for row in rows:
        by_key[row[1].lower()].append(row)
    kept, conflicts = [], 0
    for copies in by_key.values():
        if len({label for label, _ in copies}) > 1:
            conflicts += 1
            continue
        kept.append(copies[0])
    return kept, len(rows) - len(by_key), conflicts


# ---------------------------------------------------------------- 4. templates

def tokens(text):
    return frozenset(re.findall(r"[a-z0-9£$]+", text.lower()))


def near_duplicate_groups(texts, threshold=JACCARD):
    """Union-find over pairs with Jaccard >= threshold, found exactly with prefix filtering.

    Two sets with Jaccard >= t must share a token among the first |s| - ceil(t|s|) + 1
    tokens of each, when tokens are sorted rarest first, so only those prefixes are indexed.
    """
    sets = [tokens(t) for t in texts]
    df = Counter(tok for s in sets for tok in s)
    parent = list(range(len(sets)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    index = defaultdict(list)
    for i, s in enumerate(sets):
        if not s:
            continue
        ordered = sorted(s, key=lambda tok: (df[tok], tok))
        prefix = len(s) - math.ceil(threshold * len(s) - 1e-9) + 1
        seen = set()
        for tok in ordered[:prefix]:
            for j in index[tok]:
                if j in seen:
                    continue
                seen.add(j)
                other = sets[j]
                if min(len(s), len(other)) < threshold * max(len(s), len(other)):
                    continue
                inter = len(s & other)
                if inter / (len(s) + len(other) - inter) >= threshold:
                    parent[find(i)] = find(j)
            index[tok].append(i)
    return [find(i) for i in range(len(sets))]


def remove_templates(rows):
    """Keep the first message of every near-duplicate group. Returns (kept, group sizes)."""
    group_of = near_duplicate_groups([t for _, t in rows])
    kept, seen = [], set()
    for row, g in zip(rows, group_of):
        if g not in seen:
            seen.add(g)
            kept.append(row)
    return kept, Counter(group_of)


# ---------------------------------------------------------------- 5-6. stratified sampling

def stratified_split(rows, rng):
    """Split row indices 60/20/20 within each label."""
    idx = {s: [] for s in SPLITS}
    for label in ("spam", "ham"):
        members = [i for i, r in enumerate(rows) if r[0] == label]
        rng.shuffle(members)
        n_train = round(SPLITS["train"] * len(members))
        n_val = round(SPLITS["val"] * len(members))
        idx["train"] += members[:n_train]
        idx["val"] += members[n_train:n_train + n_val]
        idx["test"] += members[n_train + n_val:]
    for s in idx:
        rng.shuffle(idx[s])
    return idx


def draw_human(test_idx, rows, rng, n=N_HUMAN):
    """n test messages with the test set's spam/ham ratio."""
    spam = [i for i in test_idx if rows[i][0] == "spam"]
    ham = [i for i in test_idx if rows[i][0] == "ham"]
    n_spam = round(n * len(spam) / len(test_idx))
    chosen = rng.sample(spam, n_spam) + rng.sample(ham, n - n_spam)
    rng.shuffle(chosen)
    return chosen


# ---------------------------------------------------------------- reporting

def label_table(title, named_label_lists):
    say(f"\n== {title}")
    say(f"{'':<30}{'n':>7}{'spam':>8}{'ham':>8}{'% spam':>9}{'% ham':>9}")
    for name, labels in named_label_lists:
        c = Counter(labels)
        n = len(labels)
        say(f"{name:<30}{n:>7}{c['spam']:>8}{c['ham']:>8}{c['spam'] / n:>9.1%}{c['ham'] / n:>9.1%}")


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite an existing split and human sheet")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    if (OUT / "train.csv").exists() and not args.force:
        raise SystemExit("data/train.csv already exists. Rerunning changes the split and replaces "
                         "the blank human sheet; pass --force if you really mean it.")
    rng = random.Random(args.seed)

    original = load_sms() + load_smishing() + load_mail()
    rows = [(label, clean(text)) for label, text in original]
    empty = sum(1 for _, t in rows if not t)
    rows = [r for r in rows if r[1]]
    rows, n_dupes, n_conflicts = dedupe(rows)
    deduped_labels = [l for l, _ in rows]
    deduped = len(rows)
    rows, sizes = remove_templates(rows)
    templated = [n for n in sizes.values() if n > 1]

    label_table("Original, cleaned and final data",
                [("original (3 datasets merged)", [l for l, _ in original]),
                 ("after exact-duplicate removal", deduped_labels),
                 ("final (templates removed)", [l for l, _ in rows])])
    say(f"\nRemoved {empty} empty texts and {n_dupes} exact duplicates "
        f"({n_conflicts} texts dropped for appearing with both labels): {deduped} left.")
    say(f"Removed {deduped - len(rows)} template copies (Jaccard >= {JACCARD}): {len(templated)} templates "
        f"had 2+ copies (largest {max(sizes.values())} copies), each kept once. {len(rows)} distinct messages left.")

    idx = stratified_split(rows, rng)
    label_table("Splits (stratified by label, seed %d)" % args.seed,
                [(f"{s} ({len(idx[s]) / len(rows):.1%} of final)", [rows[i][0] for i in idx[s]]) for s in SPLITS])

    human = draw_human(idx["test"], rows, rng)
    label_table("Human subset vs. full test set (representativeness)",
                [("test set", [rows[i][0] for i in idx["test"]]),
                 ("human subset", [rows[i][0] for i in human])])

    human_set = set(human)
    sample = rng.choice([i for i in idx["test"] if i not in human_set])

    for s, name in (("train", "train.csv"), ("val", "val.csv"), ("test", "ground_truth.csv")):
        write_csv(OUT / name, ["label", "text"], [rows[i] for i in idx[s]])
    write_csv(OUT / "human.csv", ["id", "label", "text"],
              [(n + 1, rows[i][0], rows[i][1]) for n, i in enumerate(human)])
    write_csv(OUT / "human_sheet.csv", ["id", "text", "label"],
              [(n + 1, rows[i][1], "") for n, i in enumerate(human)])
    write_csv(OUT / "sample.csv", ["label", "text"], [rows[sample]])

    say(f"\nWrote train.csv, val.csv, ground_truth.csv, human.csv, human_sheet.csv, sample.csv to {OUT}")
    (OUT / "prep_report.txt").write_text("\n".join(REPORT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
