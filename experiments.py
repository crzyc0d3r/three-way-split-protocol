"""Experiments on the train / validation / test protocol itself.

Each experiment uses the same setup: a noisy synthetic classification task and
a stream of random model configurations (logistic regression fitted on a
random subset of features with a random regularisation strength). The point of
using cheap, slightly-noisy configs is that model selection then behaves like
it does in real projects: validation scores differ partly through genuine
quality and partly through luck, and the protocol determines whether that luck
contaminates your performance estimate.

Experiments:
  1. validation_overfitting  - pick best-of-N configs on ONE validation split;
                               watch the val score climb with N while the test
                               score of the winner stays flat.
  2. cv_selection            - the same selection with 5-fold CV scores;
                               the optimism gap shrinks.
  3. retrain_on_train_plus_val - after selection, refit the winner on
                               train+val before touching the test set.
  4. test_reuse              - adaptively select on the TEST set itself and
                               compare against a second, truly untouched
                               holdout: the "test" number is inflated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split


@dataclass
class Config:
    """One candidate model: a feature subset + a regularisation strength."""

    features: np.ndarray
    C: float

    def fit(self, X: np.ndarray, y: np.ndarray) -> LogisticRegression:
        model = LogisticRegression(C=self.C, max_iter=2000)
        model.fit(X[:, self.features], y)
        return model

    def score(self, model: LogisticRegression, X: np.ndarray, y: np.ndarray) -> float:
        return model.score(X[:, self.features], y)


def sample_configs(rng: np.random.Generator, n: int, n_features: int) -> list[Config]:
    configs = []
    for _ in range(n):
        k = rng.integers(3, n_features + 1)
        feats = rng.choice(n_features, size=k, replace=False)
        C = 10.0 ** rng.uniform(-3, 2)
        configs.append(Config(features=np.sort(feats), C=C))
    return configs


def make_data(seed: int, n_samples: int = 900, n_features: int = 20):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=6,
        n_redundant=4,
        flip_y=0.08,
        class_sep=0.9,
        random_state=seed,
    )
    # 60 / 20 / 20 three-way split, stratified.
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def cv_score(config: Config, X: np.ndarray, y: np.ndarray, k: int = 5) -> float:
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=0)
    scores = []
    for tr_idx, va_idx in skf.split(X, y):
        model = config.fit(X[tr_idx], y[tr_idx])
        scores.append(config.score(model, X[va_idx], y[va_idx]))
    return float(np.mean(scores))


def validation_overfitting(seed: int, budgets=(1, 10, 50, 200, 1000)) -> list[dict]:
    """Best-of-N selection on a single validation split, for growing N."""
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = make_data(seed)
    rng = np.random.default_rng(seed)
    configs = sample_configs(rng, max(budgets), X_tr.shape[1])
    val_scores, test_scores = [], []
    for cfg in configs:
        model = cfg.fit(X_tr, y_tr)
        val_scores.append(cfg.score(model, X_va, y_va))
        test_scores.append(cfg.score(model, X_te, y_te))
    val_scores = np.array(val_scores)
    test_scores = np.array(test_scores)
    rows = []
    for n in budgets:
        best = int(np.argmax(val_scores[:n]))
        rows.append(
            {
                "n_configs": n,
                "best_val": val_scores[best],
                "test_of_winner": test_scores[best],
                "gap": val_scores[best] - test_scores[best],
            }
        )
    return rows


def cv_selection(seed: int, n_configs: int = 60) -> dict:
    """Select the same kind of winner by 5-fold CV on train+val."""
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = make_data(seed)
    X_dev = np.vstack([X_tr, X_va])
    y_dev = np.concatenate([y_tr, y_va])
    rng = np.random.default_rng(seed)
    configs = sample_configs(rng, n_configs, X_dev.shape[1])
    scores = [cv_score(cfg, X_dev, y_dev) for cfg in configs]
    best = int(np.argmax(scores))
    winner = configs[best]
    model = winner.fit(X_dev, y_dev)
    test = winner.score(model, X_te, y_te)
    return {
        "n_configs": n_configs,
        "best_cv": scores[best],
        "test_of_winner": test,
        "gap": scores[best] - test,
    }


def retrain_on_train_plus_val(seed: int, n_configs: int = 200) -> dict:
    """Does refitting the selected model on train+val help on test?"""
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = make_data(seed)
    rng = np.random.default_rng(seed)
    configs = sample_configs(rng, n_configs, X_tr.shape[1])
    best_cfg, best_val = None, -np.inf
    for cfg in configs:
        model = cfg.fit(X_tr, y_tr)
        v = cfg.score(model, X_va, y_va)
        if v > best_val:
            best_val, best_cfg = v, cfg
    model_small = best_cfg.fit(X_tr, y_tr)
    test_small = best_cfg.score(model_small, X_te, y_te)
    X_dev = np.vstack([X_tr, X_va])
    y_dev = np.concatenate([y_tr, y_va])
    model_big = best_cfg.fit(X_dev, y_dev)
    test_big = best_cfg.score(model_big, X_te, y_te)
    return {"test_train_only": test_small, "test_train_plus_val": test_big}


def test_reuse(seed: int, n_configs: int = 1000) -> dict:
    """Adaptive selection directly on the test set inflates the estimate.

    We carve the nominal test set into two halves: an 'exposed' test set that
    the (bad) workflow peeks at repeatedly, and a truly untouched holdout that
    reveals the real generalisation of whatever was picked.
    """
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = make_data(seed)
    X_exposed, X_fresh, y_exposed, y_fresh = train_test_split(
        X_te, y_te, test_size=0.5, stratify=y_te, random_state=seed
    )
    rng = np.random.default_rng(seed + 7)
    configs = sample_configs(rng, n_configs, X_tr.shape[1])
    best_cfg, best_exposed = None, -np.inf
    for cfg in configs:
        model = cfg.fit(X_tr, y_tr)
        s = cfg.score(model, X_exposed, y_exposed)
        if s > best_exposed:
            best_exposed, best_cfg = s, cfg
    model = best_cfg.fit(X_tr, y_tr)
    fresh = best_cfg.score(model, X_fresh, y_fresh)
    return {
        "exposed_test_score": best_exposed,
        "fresh_holdout_score": fresh,
        "inflation": best_exposed - fresh,
    }
