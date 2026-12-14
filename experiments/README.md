# Support-ticket classifier experiment

From the repository root with the Python 3.12 virtual environment active:

```bash
python -m pip install -e ".[dev,experiment]"
python experiments/evaluate_classifier.py
```

The script prints per-category scores, confusion matrices, and each incorrect
prediction. It trains locally using the committed dataset. It needs no API key.

## Dataset and scoring

The synthetic dataset contains 40 training tickets and 24 held-out tickets,
with the same number of tickets per category within each split. Paraphrases
of the same scenario share a scenario ID and stay together. The script checks
for shared scenario IDs and repeated text across splits.

Labels represent routing intent. Active disruption takes priority when a ticket
also mentions an access request. For example, “I need access because the service
is down” is labeled `incident`. Informational requests about access policy are
`question`. Resolved notices with no action requested are `other`.

The model learns from the training split, including the vocabulary and weights
used to represent text. Both classifiers predict on the same test split.
Macro F1 averages the four category F1 scores equally. Incident recall measures
how many of the actual incidents were routed as incidents.

## Results

| Classifier | Correct | Macro F1 | Incident recall |
| --- | ---: | ---: | ---: |
| Existing rules | 13/24 | 0.543 | 3/6 |
| TF-IDF + logistic regression | 19/24 | 0.786 | 4/6 |

The rules routed “File uploads freeze halfway through for every customer” to
`other`. The learned model correctly routed it to `incident`. On the mixed
access-and-outage ticket, the rules caught the incident and the learned model
predicted `question`. Both classified a question about the access approval
process as an access request.

Keep the rules in the API for now. The 24 examples are synthetic, and the
learned model still misses two of the six incidents. Validate on a larger,
representative set of labeled tickets before making a routing change. Keep a
fresh holdout for that decision if these results guide further model tuning.
