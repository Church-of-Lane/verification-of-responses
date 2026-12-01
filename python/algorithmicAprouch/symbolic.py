"""Symbolic (rule-based) spam detector.

    python symbolic.py                 # predicts the message in data/sample.csv
    python symbolic.py "some text"     # predicts the given text
    python symbolic.py --eval          # scores val, test and the human subset

--eval writes (in data/results/)
    symbolic_eval.csv     label,text   predictions for the full test set, same order as ground_truth.csv
    symbolic_results.txt  metrics with 95% intervals, confusion matrices, rule breakdown
                          (val for rule changes, test for reporting), timing and example test mistakes

Rules, checked in order (the first one that fires decides "spam"; otherwise "ham"):
    1) the message contains SPAM_WORDS phrases at least SPAM_WORD_THRESHOLD times in total
       (case-insensitive substring counts)
    2) the message contains more than one "!"
    3) the message contains at least CAPS_WORD_THRESHOLD all-caps words of 2+ characters
"""
import argparse
import csv
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
RESULTS = DATA / "results"
SAMPLE_PATH = DATA / "sample.csv"
N_EXAMPLES = 5
SEED = 211
SPAM_WORD_THRESHOLD = 4
CAPS_WORD_THRESHOLD = 3

SPAM_WORDS = [
    '0%',
    '0% risk',
    '777',
    '99%',
    '99.9%',
    '100%',
    '100% more',
    '#1',
    '$$$',
    '100% free',
    '100% satisfied',
    '4U',
    '50% off',
    'Accept credit cards',
    'Acceptance',
    'Access',
    'Access now',
    'Access for free',
    'Accordingly',
    'Act Now',
    'Act immediately',
    'Action',
    'Action required',
    'Ad',
    'Additional income',
    'Addresses on CD',
    'Affordable',
    'Affordable deal',
    'All natural',
    'All new',
    'Amazed',
    'Amazing',
    'Amazing offer',
    'Amazing stuff',
    'Apply here',
    'Apply now',
    'Apply Online',
    'As seen on',
    'At no cost',
    'Auto email removal',
    'Avoid',
    'Avoid bankruptcy',
    'Bargain',
    'Be amazed',
    'Be surprised',
    'Be your own boss',
    'Believe me',
    'Being a member',
    'Beneficiary',
    'Best bargain',
    'Best deal',
    'Best price',
    'Best offer',
    'Beverage',
    'Big bucks',
    'Bill 1618',
    'Billing',
    'Billing address',
    'Billionaire',
    'Billion',
    'Billion dollars',
    'Bonus',
    'Boss',
    'Brand new pager',
    'Bulk email',
    'Buy',
    'Buy now',
    'Buy direct',
    'Buying judgments',
    'Cable converter',
    'Call',
    'Call free',
    'Call me',
    'Call now',
    'Calling creditors',
    'Can’t live without',
    'Cancel',
    'Cancel at any time',
    'Cancel now',
    'Cancellation required',
    'Cannot be combined with any other offer',
    'Cards accepted',
    'Cash',
    'Cash out',
    'Cash bonus',
    'Cashcashcash',
    'Casino',
    'Celebrity',
    'Cell phone cancer scam',
    'Cents on the dollar',
    'Certified',
    'Chance',
    'Cheap',
    'Check',
    'Check or money order',
    'Claims',
    'Claim now',
    'Claim your discount',
    'Claims not to be selling anything',
    'Claims to be in accordance with some spam law',
    'Claims to be legal',
    'Clearance',
    'Click',
    'Click below',
    'Click here',
    'Click now',
    'Click to get',
    'Click to remove',
    'Collect',
    'Collect child support',
    'Compare',
    'Compare now',
    'Compare online',
    'Compare rates',
    'Compete for your business',
    'Confidentially on all orders',
    'Congratulations',
    'Consolidate debt and credit',
    'Consolidate your debt',
    'Copy accurately',
    'Copy DVDs',
    'Costs',
    'Credit',
    'Credit bureaus',
    'Credit card offers',
    'Cures',
    'Cures baldness',
    'Deal',
    'Dear]',
    'Debt',
    'Diagnostics',
    'Dig up dirt on friends',
    'Direct email',
    'Direct marketing',
    'Discount',
    'Do it now',
    'Do it today',
    'Don’t delete',
    'Don’t hesitate',
    'Dormant',
    'Double your',
    'Double your cash',
    'Double your income',
    'Double your wealth',
    'Drastically reduced',
    'Earn',
    'Earn $',
    'Earn extra cash',
    'Earn money',
    'Earn monthly',
    'Earn from home',
    'Earn per month',
    'Earn per week',
    'Easy terms',
    'Eliminate bad credit',
    'Eliminate debt',
    'Email extractor',
    'Email harvest',
    'Email marketing',
    'Exclusive deal',
    'Expect to earn',
    'Expire',
    'Explode your business',
    'Extra',
    'Extra cash',
    'Extra income',
    'Extract email',
    'Free',
    'Fantastic',
    'Fantastic deal',
    'Fantastic offer',
    'Fast cash',
    'Fast Viagra delivery',
    'Financial freedom',
    'Financially independent',
    'For free',
    'For instant access',
    'For just $',
    'For Only',
    'For you',
    'Form',
    'Free access',
    'Free bonus',
    'Free cell phone',
    'Free consultation',
    'Free DVD',
    'Free gift',
    'Free grant money',
    'Free hosting',
    'Free info',
    'Free information',
    'Free installation',
    'Free instant',
    'Free investment',
    'Free iPhone',
    'Free leads',
    'Free Macbook',
    'Free membership',
    'Free money',
    'Free offer',
    'Free preview',
    'Free priority mail',
    'Free quote',
    'Free sample',
    'Free trial',
    'Free website',
    'Freedom',
    'Friend',
    'Full refund',
    'Get',
    'Get it now',
    'Get out of debt',
    'Get paid',
    'Get started now',
    'Gift certificate',
    'Give it away',
    'Giving away',
    'Great',
    'Great deal',
    'Great offer',
    'Guarantee',
    'Guaranteed',
    'Guaranteed deposit',
    'Guaranteed income',
    'Guaranteed payment',
    'Have you been turned down?',
    'Hello',
    'Here',
    'Hidden',
    'Hidden assets',
    'Hidden charges',
    'Hidden fees',
    'High score',
    'Home',
    'Home based',
    'Home employment',
    'Home based business',
    'Human growth hormone',
    'Huge discount',
    'Hurry up',
    'If only it were that easy',
    'Important information regarding',
    'Important notification',
    'In accordance with laws',
    'Income',
    'Income from home',
    'Increase sales',
    'Increase traffic',
    'Increase your chances',
    'Increase your sales',
    'Incredible deal',
    'Info you requested',
    'Information you requested',
    'Instant',
    'Instant earnings',
    'Instant income',
    'Insurance',
    'Internet market',
    'Internet marketing',
    'Investment',
    'Investment decision',
    'It’s effective',
    'Join millions',
    'Join millions of Americans',
    'Junk',
    'Laser printer',
    'Leave',
    'Legal',
    'Legal notice',
    'Life',
    'Life Insurance',
    'Lifetime',
    'Lifetime access',
    'Lifetime deal',
    'Limited amount',
    'Limited number',
    'Limited offer',
    'Limited supply',
    'Limited time',
    'Limited time offer',
    'Limited time only',
    'Loan',
    'Long distance phone offer',
    'Lose',
    'Lose weight',
    'Lose weight spam',
    'Lower interest rates',
    'Lower monthly payment',
    'Lower your mortgage rate',
    'Lowest insurance rates',
    'Lowest price',
    'Lowest rate',
    'Luxury',
    'Luxury car',
    'Mail in order form',
    'Maintained',
    'Make $',
    'Make money',
    'Marketing',
    'Marketing solutions',
    'Mass email',
    'Medicine',
    'Medium',
    'Meet girls',
    'Meet me',
    'Meet singles',
    'Meet women',
    'Member',
    'Member stuff',
    'Message contains',
    'Message contains disclaimer',
    'Million',
    'Millionaire',
    'Million dollars',
    'Miracle',
    'MLM',
    'Money',
    'Money back',
    'Money making',
    'Month trial offer',
    'More Internet Traffic',
    'Mortgage',
    'Mortgage rates',
    'Multi-level marketing',
    'Name brand',
    'Never',
    'Never before',
    'New customers only',
    'New domain extensions',
    'Nigerian',
    'No age restrictions',
    'No catch',
    'No claim forms',
    'No cost',
    'No credit check',
    'No deposit required',
    'No disappointment',
    'No experience',
    'No fees',
    'No gimmick',
    'No hidden',
    'No hidden costs',
    'No hidden fees',
    'No interests',
    'No inventory',
    'No investment',
    'No investment required',
    'No medical exams',
    'No middleman',
    'No obligation',
    'No payment required',
    'No purchase necessary',
    'No questions asked',
    'No selling',
    'No strings attached',
    'No-obligation',
    'Not intended',
    'Not junk',
    'Not scam',
    'Not spam',
    'Now',
    'Now only',
    'Number 1',
    'Number one',
    'Obligation',
    'Offshore',
    'Offer',
    'Offer expires',
    'Once in lifetime',
    'Once in a lifetime',
    'One hundred percent free',
    'One hundred percent guaranteed',
    'One time',
    'One time mailing',
    'Online biz opportunity',
    'Online degree',
    'Online job',
    'Online income',
    'Online marketing',
    'Online pharmacy',
    'Only',
    'Only $',
    'Open Opportunity',
    'Opt in',
    'Order',
    'Order now',
    'Order shipped by',
    'Order status',
    'Order today',
    'Outstanding values',
    'Passwords',
    'Pennies a day',
    'Per day',
    'Per month',
    'Per week',
    'Performance',
    'Phone',
    'Please read',
    'Potential earnings',
    'Pre-approved',
    'Presently',
    'Price',
    'Price protection',
    'Print form signature',
    'Print out and fax',
    'Priority mail',
    'Prize',
    'Problem',
    'Produced and sent out',
    'Profits',
    'Promise',
    'Promise you',
    'Purchase',
    'Pure profits',
    'Quote',
    'Rates',
    'Real thing',
    'Refinance',
    'Refinance home',
    'Refund',
    'Removal',
    'Removal instructions',
    'Remove',
    'Removes wrinkles',
    'Request',
    'Request now',
    'Request today',
    'Requires initial investment',
    'Reserves the right',
    'Reverses',
    'Reverses aging',
    'Risk free',
    'Risk-free',
    'Rolex',
    'Round the world',
    'S 1618',
    'Safeguard notice',
    'Sale',
    'Sample',
    'Satisfaction',
    'Satisfaction guaranteed',
    'Save $',
    'Save money',
    'Save now',
    'Save big money',
    'Save up to',
    'Score',
    'Score with babes',
    'Search engine listings',
    'Search engines',
    'Section 301',
    'See for yourself',
    'Sent in compliance',
    'Serious',
    'Serious cash',
    'Serious only',
    'Serious offer',
    'Shopper',
    'Shopping spree',
    'Sign up free today',
    'Social security number',
    'Solution',
    'Spam',
    'Special deal',
    'Special discount',
    'Special for you',
    'Special offer',
    'Special promotion',
    'Stainless steel',
    'Stock alert',
    'Stock disclaimer statement',
    'Stock pick',
    'Stop',
    'Stop calling me',
    'Stop emailing me',
    'Stop snoring',
    'Strong buy',
    'Stuff on sale',
    'Subject to cash',
    'Subject to credit',
    'Subscribe',
    'Subscribe now',
    'Subscribe for free',
    'Success',
    'Supplies',
    'Supplies are limited',
    'Take action',
    'Take action now',
    'Talks about hidden charges',
    'Talks about prizes',
    'Teen',
    'Tells you it’s an ad',
    'Terms',
    'Terms and conditions',
    'The best rates',
    'The following form',
    'They keep your money — no refund!',
    'They’re just giving it away',
    'This isn’t a scam',
    'This isn’t junk',
    'This isn’t spam',
    'This won’t last',
    'Thousands',
    'Time limited',
    'Traffic',
    'Trial',
    'Undisclosed recipient',
    'University diplomas',
    'Unlimited',
    'Unsecured credit',
    'Unsecured debt',
    'Unsolicited',
    'Unsubscribe',
    'Urgent',
    'US dollars',
    'Vacation',
    'Vacation offers',
    'Valium',
    'Viagra',
    'Vicodin',
    'VIP',
    'Visit our website',
    'Wants credit card',
    'Warranty',
    'Warranty expired',
    'We hate spam',
    'We honor all',
    'Web traffic',
    'Website visitors',
    'Weekend getaway',
    'Weight',
    'Weight loss',
    'What are you waiting for?',
    'What’s keeping you?',
    'While available',
    'While in stock',
    'While supplies last',
    'While you sleep',
    'Who really wins?',
    'Why pay more?',
    'Wife',
    'Will not believe your eyes',
    'Win',
    'Winner',
    'Winning',
    'Won',
    'Work from home',
    'Xanax',
    'You are a winner!',
    'You have been chosen',
    'You have been selected',
    'Your chance',
    'Your income',
    'Your status',
    'Zero chance',
    'Zero percent',
    'Zero risk',
    'Act fast',
    'Act before midnight',
    'Deadline today',
    "Don't delay",
    "Don't miss out",
    "Don't miss this",
    "Don't wait",
    'Ends tonight',
    'Expires today',
    'Expires soon',
    'Final call',
    'Final hours',
    'Final notice',
    'Flash sale',
    'Going fast',
    'Hurry',
    'Immediate action',
    'Instant access',
    'Last chance',
    'Last minute',
    'One day only',
    'Only a few left',
    'Respond immediately',
    'Sale ends soon',
    'Time is running out',
    'Time sensitive',
    'Today only',
    'Urgent response required',
    'While stocks last',
    "Before it's too late",
    '100% refund',
    'Bad credit',
    'Cash prize',
    'Claim your money',
    'Consolidate debt',
    'Debt free',
    'Double your money',
    'Easy money',
    'Get rich quick',
    'Get rich',
    'Increase your income',
    'Make money fast',
    'Passive income',
    'Pure profit',
    'Quick cash',
    'Do not delete',
    'For you only',
    'No experience needed',
    'They keep your money',
    'This is not spam',
    "You're a winner",
    '100% guaranteed',
    'Awesome results',
    'Best rates',
    'Guaranteed results',
    'Life-changing',
    'Lose weight fast',
    'No risk',
    'Outstanding value',
    'Proven results',
    'Results guaranteed',
    'Unbeatable',
    'Unlimited access',
    'You will love',
    "You won't believe",
    'Cialis',
    'Dear friend',
    'Dig up dirt',
    'Lose inches',
    'Replica watches',
    'Wire transfer',
    'You have won',
    'Your bank account',
    'Nigerian prince',
    'Adult content',
    'As good as new',
    'Cell phone cancer',
    'Laser printer cartridges',
    'Lower interest rate',
    'Lower your mortgage',
    'Phone psychic',
    'B4',
    'Business proposal',
    'Click here now',
    'Click this link',
    'Dear beneficiary',
    'Dear customer',
    'Dear sir or madam',
    'Dear sir',
    'Dear valued customer',
    'Esteemed customer',
    'For immediate release',
    'From the desk of',
    'I need your help',
    'Kindly do the needful',
    'Kindly revert',
    'Letter of intent',
    'My dear',
    'Next of kin',
    'Official notification',
    'Reply asap',
    'Strictly confidential',
    'Urgent assistance',
    'Verify your account',
    'Verify your identity',
    'We noticed suspicious activity',
    'Your account has been suspended',
    'Your account will be closed',
    'Your account will be suspended',
    'Your immediate attention',
    'Your password will expire',
]


def spam_word_count(text):
    lower = text.lower()
    return sum(lower.count(word.lower()) for word in SPAM_WORDS)


def caps_words(text):
    """All-caps words of 2+ characters (e.g. FREE, URGENT, TXT)."""
    return [word for word in text.split() if word.isupper() and len(word) > 1]


def classify(text):
    """(label, reason): reason names the rule that fired, or why none did."""
    count = spam_word_count(text)
    if count >= SPAM_WORD_THRESHOLD:
        return "spam", f"rule 1: {count} spam-word matches (>= {SPAM_WORD_THRESHOLD})"
    if text.count("!") > 1:
        return "spam", f"rule 2: {text.count('!')} exclamation marks"
    caps = caps_words(text)
    if len(caps) >= CAPS_WORD_THRESHOLD:
        return "spam", f"rule 3: {len(caps)} all-caps words {caps[:5]}"
    return "ham", f"no rule fired ({count} spam-word matches)"


def isSpam(text):
    """Label only ("spam" or "ham")."""
    return classify(text)[0]



# ---------------------------------------------------------------- evaluation (--eval)

def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [(r["label"], r["text"]) for r in csv.DictReader(f)]


def run(rows):
    """Predictions, rule reasons and seconds per message."""
    start = time.perf_counter()
    out = [classify(text) for _, text in rows]
    seconds = (time.perf_counter() - start) / len(rows)
    return [label for label, _ in out], [reason for _, reason in out], seconds


def report(title, rows, preds, seconds):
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
            f"Time              : {seconds * 1e6:.1f} microseconds per message",
            ""]


def rule_breakdown(title, rows, preds, reasons):
    """How often each rule decides, and how often it is right when it does."""
    out = [f"===== Rule breakdown on the {title} (first rule that fires decides) ====="]
    fired = Counter()
    right = Counter()
    for (label, _), pred, reason in zip(rows, preds, reasons):
        rule = reason.split(":")[0] if reason.startswith("rule") else "no rule (ham)"
        fired[rule] += 1
        right[rule] += pred == label
    for rule in sorted(fired):
        out.append(f"{rule:<15} decides {fired[rule]:>5} messages, correct {right[rule]:>5} "
                   f"({right[rule] / fired[rule]:.1%})")
    out.append("")
    return out


def examples(rows, preds, reasons):
    """A few random false positives and false negatives with the rule that decided."""
    rng = random.Random(SEED)
    out = []
    for kind, true, pred in (("False positives (ham called spam)", "ham", "spam"),
                             ("False negatives (spam called ham)", "spam", "ham")):
        idx = [i for i, (l, _) in enumerate(rows) if l == true and preds[i] == pred]
        out.append(f"===== {kind}: {len(idx)} in total, {min(N_EXAMPLES, len(idx))} random examples =====")
        for i in sorted(rng.sample(idx, min(N_EXAMPLES, len(idx)))):
            out.append(f"  [{reasons[i]}]  {rows[i][1][:160]}")
        out.append("")
    return out


def evaluate():
    """Score val, test and the human subset; write symbolic_eval.csv and symbolic_results.txt."""
    global metrics, wilson, bootstrap_f1
    from eval import bootstrap_f1, metrics, wilson     # same metric code as the final evaluation
    RESULTS.mkdir(parents=True, exist_ok=True)
    val = read(DATA / "val.csv")
    test = read(DATA / "ground_truth.csv")
    with open(DATA / "human.csv", newline="", encoding="utf-8") as f:
        human = [(r["label"], r["text"]) for r in csv.DictReader(f)]

    val_preds, val_reasons, val_s = run(val)
    test_preds, test_reasons, test_s = run(test)
    human_preds, _, human_s = run(human)

    with open(RESULTS / "symbolic_eval.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "text"])
        w.writerows(zip(test_preds, (text for _, text in test)))

    out = [f"Symbolic approach (rules in symbolic.py, spam-word threshold {SPAM_WORD_THRESHOLD}, "
           f"caps-word threshold {CAPS_WORD_THRESHOLD}). Positive class = spam.",
           f"Run: {datetime.now():%Y-%m-%d %H:%M}", ""]
    out += report("Validation set (development)", val, val_preds, val_s)
    out += report("Test set", test, test_preds, test_s)
    out += report("Human subset (50 test messages)", human, human_preds, human_s)
    out += rule_breakdown("validation set (use this one for rule changes)", val, val_preds, val_reasons)
    out += rule_breakdown("test set (reporting only, not for tuning)", test, test_preds, test_reasons)
    out += ["Example mistakes below are from the test set, for the failure analysis.", ""]
    out += examples(test, test_preds, test_reasons)

    text = "\n".join(out)
    (RESULTS / "symbolic_results.txt").write_text(text + "\n", encoding="utf-8")
    sys.stdout.reconfigure(errors="replace")      # some messages contain characters the console can't show
    print(text)
    print(f"Wrote {RESULTS / 'symbolic_eval.csv'} and {RESULTS / 'symbolic_results.txt'}")



def predict_one(text=None):
    """Print the prediction for the given text, or for the message in sample.csv."""
    truth = None
    if text is None:
        with open(SAMPLE_PATH, newline="", encoding="utf-8") as f:
            row = next(csv.DictReader(f))
        text, truth = row["text"], row["label"]
    label, reason = classify(text)
    print(f"Message   : {text}")
    print(f"Prediction: {label}   ({reason})")
    if truth is not None:
        print(f"True label: {truth}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="message to classify (default: data/sample.csv)")
    ap.add_argument("--eval", action="store_true", help="score val, test and the human subset")
    args = ap.parse_args()
    if args.eval:
        evaluate()
    else:
        predict_one(" ".join(args.text) if args.text else None)
