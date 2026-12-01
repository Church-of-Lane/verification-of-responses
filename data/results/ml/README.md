# Deep learning approach: trained models

Everything in this folder is produced by `python/TrainAprouch/ml_train.py` (training) and
`python/TrainAprouch/ml_inference.py --eval` (evaluation). Nothing here is edited by hand.

## Model

Embedding → bidirectional LSTM → dropout → one sigmoid output (p(spam)). Messages are split into
words with Keras `TextVectorization`, with no lower-casing or punctuation stripping, so casing like
"FREE" is kept. The vocabulary is learned from the training set only. A message is labelled spam
when p(spam) > 0.5. All weights are trained from scratch: no pretrained embeddings and no frozen
layers.

| Setting | Value |
|---|---|
| Vocabulary size (max) | 20,000 |
| Tokens per message | 128 (longer messages cut, shorter padded) |
| Embedding size | 128 |
| LSTM units per direction | **tuned: 32 / 64 / 128** |
| Dropout | 0.3 |
| Optimizer | Adam, learning rate 0.001 |
| Loss | binary cross-entropy |
| Batch size | 64 |
| Epochs | up to 10; stops after 3 epochs without validation-loss improvement |
| Seed | 211 |

## Versions (hyperparameter search)

The three versions differ only in LSTM size. Everything else is fixed.

| Version | LSTM units per direction |
|---|---|
| `v1` | 32 |
| `v2` | 64 |
| `v3` | 128 |

For each version, the weights kept are from the epoch with the **lowest validation loss**. The
version used for the final results is chosen by **validation F1** (ties: lower validation loss).
The test set is not used for any of these choices. The chosen version is recorded in
`ml_summary.json` (`best_version`), and the full comparison is in `ml_train_results.txt`.

## Files

```
ml/
├── README.md                  this file
├── ml_train_results.txt       hyperparameter table (train + validation metrics) and the chosen version
├── ml_summary.json            same, machine readable; ml_inference.py reads "best_version" from it
├── ml_results.txt             final evaluation of the chosen version (val, test, human subset),
│                              written by ml_inference.py --eval
└── v1/, v2/, v3/              one folder per version:
    ├── model.keras            the trained model (architecture + weights of the kept epoch)
    ├── vocab.json             vocabulary list (index = token id) learned from train.csv
    ├── config.json            hyperparameters, kept epoch, parameter count, training time,
    │                          train/validation loss, accuracy, precision, recall, F1
    ├── history.csv            Keras metrics after every epoch (train and val_*)
    ├── history_tenth_epoch.csv  the same metrics every tenth of an epoch (for the curve)
    └── training_curves.png    train vs validation curves; dotted line = kept epoch
```

The test-set predictions are saved one level up, in `data/results/ml_eval.csv`, next to the other
approaches' prediction files.

## About the `.keras` format

`model.keras` is Keras 3's native save format: a zip archive holding the model's architecture
(`config.json`), its trained weights (`model.weights.h5`) and metadata. It does **not** contain the
tokenizer. The vocabulary is stored separately in `vocab.json` and must be loaded with the model.

## How to use

From `python/TrainAprouch/`:

```
python ml_train.py                  # train all versions (or --version v2 for one)
python ml_inference.py              # predict the message in data/sample.csv with the chosen version
python ml_inference.py "some text"  # predict any message
python ml_inference.py --eval       # write ml_eval.csv and ml_results.txt
python ml_inference.py --version v1 # use a specific version instead of the chosen one
```

Loading a model in your own code:

```python
import json, keras
from keras import layers

folder = "data/results/ml/v2"
cfg = json.load(open(f"{folder}/config.json"))
vocab = json.load(open(f"{folder}/vocab.json", encoding="utf-8"))
vectorizer = layers.TextVectorization(output_sequence_length=cfg["SEQ_LEN"], standardize=None,
                                      vocabulary=vocab[2:])   # entries 0-1 are padding and [UNK]
model = keras.models.load_model(f"{folder}/model.keras")
p_spam = model.predict(vectorizer(["WIN a FREE prize! Call now"]))[0, 0]
```
