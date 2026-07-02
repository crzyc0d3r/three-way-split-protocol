# three-way-split-protocol

Runnable experiments on the **train / validation / test protocol itself** —
what each set is for, how validation scores become dishonest when you tune on
them too much, and what "the test set can only answer once" actually costs
when you ignore it.

This is deliberately *not* about preprocessing leakage (fitting scalers on
test data etc.); for that failure mode see the companion project
`data-leakage-lab`. Here every individual model is
trained perfectly cleanly — the bias comes purely from **how the splits are
used for selection and reporting**.

## The four experiments

All experiments share one setup: a noisy synthetic classification task and a
stream of cheap random model configurations (logistic regression on a random
feature subset with a random regularisation strength). Scores therefore vary
partly through genuine quality and partly through luck — exactly the regime in
which the split protocol matters. Results are averaged over several dataset
seeds.

1. **Validation overfitting.** Pick the best of N configs on a single
   validation split, for N = 1 … 1000. The winner's validation score keeps
   climbing with N; its test score plateaus. The growing "optimism gap" is
   pure selection noise — every decision made on the validation set leaks
   information from it into your model choice.
2. **CV-based selection.** The same selection driven by 5-fold
   cross-validation scores. Averaging over folds damps the luck component,
   shrinking the optimism gap.
3. **Retrain on train + validation.** Once the configuration is frozen, the
   validation set has served its purpose — refitting the winner on
   train + validation gives the final model more data before its single
   encounter with the test set.
4. **Test-set reuse.** The cautionary tale: adaptively select on the test set
   itself (1000 peeks) and then check the winner on a truly untouched holdout.
   The "test" number is inflated; the exposed test set has silently become a
   second validation set.

## Code map

| File | Purpose |
| --- | --- |
| `experiments.py` | Data generation (stratified 60/20/20 split), the random `Config` search space, k-fold CV scoring, and the four experiment functions. |
| `run_protocol.py` | CLI entry point: runs each experiment over several seeds, prints averaged tables plus a summary of the honest protocol. |
| `requirements.txt` | numpy + scikit-learn. |

```mermaid
flowchart TD
    G[synthetic dataset] --> S[60/20/20 stratified split]
    S --> E1[1. best-of-N on one\nvalidation split]
    S --> E2[2. best-of-N via\n5-fold CV]
    S --> E3[3. retrain winner on\ntrain + val]
    S --> E4[4. adaptive selection\non the test set]
    E1 --> R[averaged tables:\noptimism gap, inflation]
    E2 --> R
    E3 --> R
    E4 --> R
```

## Run it

```bash
pip install -r requirements.txt
python run_protocol.py            # ~30-60 s on CPU
python run_protocol.py --replicates 3   # faster, noisier
```

## The protocol in one place

1. Split train / validation / test up front (stratified for imbalance,
   chronological for time series, grouped when samples share an entity).
2. Fit everything — features, preprocessing, model — on train only.
3. Select models on validation; prefer k-fold CV when data is limited or many
   configurations are being compared, and nested CV for rigorous tuning.
4. Freeze the choice, retrain on train + validation.
5. Evaluate on the test set exactly once. If you go back and iterate after
   seeing the test score, the test set is exposed and its next verdict is
   biased.

## Upstream

- [scikit-learn](https://scikit-learn.org/) (`train_test_split`, `StratifiedKFold`, `GroupKFold` for the grouped case)
- [NumPy](https://numpy.org/)
