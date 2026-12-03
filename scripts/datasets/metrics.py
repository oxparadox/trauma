"""Classification metrics without sklearn.

Used by BERT training and offline evaluation. Recall@k and MRR describe BERT as
a shortlist generator, not only as a top-1 classifier.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if not y_true:
        return 0.0
    hits = sum(gold == pred for gold, pred in zip(y_true, y_pred))
    return hits / len(y_true)


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def per_class_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> dict[str, dict[str, float]]:
    names = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    true_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    pair_counts: Counter[tuple[str, str]] = Counter(zip(y_true, y_pred))
    report: dict[str, dict[str, float]] = {}
    for name in names:
        tp = pair_counts[(name, name)]
        support = true_counts[name]
        predicted = pred_counts[name]
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        report[name] = {
            "precision": precision,
            "recall": recall,
            "f1": _f1(precision, recall),
            "support": float(support),
        }
    return report


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    report = per_class_report(y_true, y_pred)
    if not report:
        return 0.0
    return sum(row["f1"] for row in report.values()) / len(report)


def weighted_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    report = per_class_report(y_true, y_pred)
    total = sum(row["support"] for row in report.values())
    if not total:
        return 0.0
    return sum(row["f1"] * row["support"] for row in report.values()) / total


def confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> dict[str, dict[str, int]]:
    names = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    matrix = {gold: {pred: 0 for pred in names} for gold in names}
    for gold, pred in zip(y_true, y_pred):
        if gold not in matrix:
            matrix[gold] = {name: 0 for name in names}
        if pred not in matrix[gold]:
            for row in matrix.values():
                row[pred] = 0
        matrix[gold][pred] = matrix[gold].get(pred, 0) + 1
    return matrix


def recall_at_k(
    y_true: Sequence[str],
    ranked: Sequence[Sequence[str]],
    k: int,
) -> float:
    if not y_true:
        return 0.0
    hits = 0
    for gold, candidates in zip(y_true, ranked):
        if gold in candidates[:k]:
            hits += 1
    return hits / len(y_true)


def mean_reciprocal_rank(
    y_true: Sequence[str],
    ranked: Sequence[Sequence[str]],
) -> float:
    if not y_true:
        return 0.0
    total = 0.0
    for gold, candidates in zip(y_true, ranked):
        rank = None
        for index, name in enumerate(candidates, start=1):
            if name == gold:
                rank = index
                break
        total += (1.0 / rank) if rank else 0.0
    return total / len(y_true)


def classification_summary(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    ranked: Sequence[Sequence[str]] | None = None,
    ks: Iterable[int] = (1, 3, 5, 7),
) -> dict:
    summary: dict = {
        "n": len(y_true),
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "weighted_f1": weighted_f1(y_true, y_pred),
        "per_class": per_class_report(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
    if ranked is not None:
        summary["mrr"] = mean_reciprocal_rank(y_true, ranked)
        summary["recall_at_k"] = {f"recall@{k}": recall_at_k(y_true, ranked, k) for k in ks}
    return summary


def intent_in_acceptable(
    predicted: str,
    gold: str,
    acceptable: Sequence[str] | None = None,
) -> bool:
    allowed = list(acceptable) if acceptable else [gold]
    return predicted in allowed
