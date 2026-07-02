"""Run all four split-protocol experiments and print averaged results.

Usage:
    python run_protocol.py [--replicates 5]

Each experiment is repeated over several dataset seeds and averaged, so the
numbers reflect the systematic effect of the protocol rather than one lucky
split.
"""

from __future__ import annotations

import argparse

import numpy as np

from experiments import (
    cv_selection,
    retrain_on_train_plus_val,
    test_reuse,
    validation_overfitting,
)

BUDGETS = (1, 10, 50, 200, 1000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=5)
    args = parser.parse_args()
    seeds = range(args.replicates)

    # --- 1. Validation overfitting ------------------------------------------
    print("=" * 72)
    print("1) Best-of-N selection on a SINGLE validation split")
    print("   (averaged over", args.replicates, "dataset seeds)")
    print("=" * 72)
    per_seed = [validation_overfitting(s, BUDGETS) for s in seeds]
    print(f"{'configs tried':>14} | {'best val acc':>12} | {'test of winner':>14} | {'optimism gap':>12}")
    for i, n in enumerate(BUDGETS):
        val = np.mean([r[i]["best_val"] for r in per_seed])
        te = np.mean([r[i]["test_of_winner"] for r in per_seed])
        gap = np.mean([r[i]["gap"] for r in per_seed])
        print(f"{n:>14} | {val:>12.3f} | {te:>14.3f} | {gap:>12.3f}")
    print(
        "\nThe validation score of the winner keeps climbing with N, but the\n"
        "test score of that same winner plateaus: the climb is selection\n"
        "noise. Every pick made on the validation set leaks information from\n"
        "it into your model choice.\n"
    )

    # --- 2. CV-based selection ----------------------------------------------
    print("=" * 72)
    print("2) Selecting with 5-fold cross-validation instead")
    print("=" * 72)
    rows = [cv_selection(s) for s in seeds]
    cv = np.mean([r["best_cv"] for r in rows])
    te = np.mean([r["test_of_winner"] for r in rows])
    gap = np.mean([r["gap"] for r in rows])
    print(f"  best CV accuracy (60 configs) : {cv:.3f}")
    print(f"  test accuracy of the winner   : {te:.3f}")
    print(f"  optimism gap                  : {gap:.3f}")
    print(
        "\nAveraging over k folds damps the luck component of each score, so\n"
        "the selected score is a far less optimistic estimate than the\n"
        "single-split winner above.\n"
    )

    # --- 3. Retrain on train+val ---------------------------------------------
    print("=" * 72)
    print("3) After selection: retrain the winner on train + validation")
    print("=" * 72)
    rows = [retrain_on_train_plus_val(s) for s in seeds]
    small = np.mean([r["test_train_only"] for r in rows])
    big = np.mean([r["test_train_plus_val"] for r in rows])
    print(f"  test acc, fitted on train only        : {small:.3f}")
    print(f"  test acc, refitted on train + val     : {big:.3f}")
    print(
        "\nOnce hyperparameters are frozen, the validation set has done its\n"
        "job — folding it back into training gives the final model more data\n"
        "before its one and only encounter with the test set.\n"
    )

    # --- 4. Test-set reuse -----------------------------------------------------
    print("=" * 72)
    print("4) The cost of peeking: adaptive selection on the test set")
    print("=" * 72)
    rows = [test_reuse(s) for s in seeds]
    exposed = np.mean([r["exposed_test_score"] for r in rows])
    fresh = np.mean([r["fresh_holdout_score"] for r in rows])
    print(f"  score on the test set it was tuned on : {exposed:.3f}")
    print(f"  score on a truly untouched holdout    : {fresh:.3f}")
    print(f"  inflation                             : {exposed - fresh:.3f}")
    print(
        "\nSelecting on the test set 1000 times turns it into a second\n"
        "validation set: the reported number is no longer an unbiased\n"
        "estimate of real-world performance. The test set answers exactly\n"
        "one question — 'how good is the final model?' — and it can only\n"
        "answer it once.\n"
    )

    print("Protocol summary:")
    print("  1. Split train / validation / test (stratified; chronological")
    print("     for time series; grouped when samples share an entity).")
    print("  2. Fit everything (features, preprocessing, model) on train only.")
    print("  3. Select models on validation — prefer k-fold CV when data is")
    print("     limited or many configurations are compared.")
    print("  4. Freeze the choice, retrain on train + validation.")
    print("  5. Evaluate on test exactly once, and never let the result feed")
    print("     back into modeling decisions.")


if __name__ == "__main__":
    main()
