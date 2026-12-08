from collections import defaultdict

import numpy as np
from seqeval.metrics.v1 import _prf_divide


def compute_prf(y_true, y_pred):
    """Micro precision/recall/F1 over (type, (start, end)) spans; y_true/y_pred are per-document lists."""
    entities_true, entities_pred = defaultdict(set), defaultdict(set)
    for i, (true, pred) in enumerate(zip(y_true, y_pred)):
        for type_name, span in true:
            entities_true[type_name].add((span, i))
        for type_name, span in pred:
            entities_pred[type_name].add((span, i))

    types = set(entities_true) | set(entities_pred)
    tp_sum = np.array([sum(len(entities_true[t] & entities_pred[t]) for t in types)])
    pred_sum = np.array([sum(len(entities_pred[t]) for t in types)])
    true_sum = np.array([sum(len(entities_true[t]) for t in types)])

    warn_for = ('precision', 'recall', 'f-score')
    precision = _prf_divide(tp_sum, pred_sum, 'precision', 'predicted', 'micro', warn_for, zero_division='warn')
    recall = _prf_divide(tp_sum, true_sum, 'recall', 'true', 'micro', warn_for, zero_division='warn')
    denominator = precision + recall
    denominator[denominator == 0.] = 1
    f_score = 2 * (precision * recall) / denominator
    return precision[0], recall[0], f_score[0]


class Evaluator:
    def __init__(self, all_true, all_outs):
        self.all_true = all_true  # per document: [(start, end, type), ...]
        self.all_outs = all_outs  # per document: [(start, end, type, score), ...]

    def evaluate(self):
        true = [[(lab, (s, e)) for s, e, lab in doc] for doc in self.all_true]
        pred = [[(lab, (s, e)) for s, e, lab, _ in doc] for doc in self.all_outs]
        precision, recall, f1 = compute_prf(true, pred)
        return f"P: {precision:.2%}\tR: {recall:.2%}\tF1: {f1:.2%}\n", f1


def is_nested(idx1, idx2):
    # True if idx2 is nested inside idx1 or vice versa
    return (idx1[0] <= idx2[0] and idx1[1] >= idx2[1]) or (idx2[0] <= idx1[0] and idx2[1] >= idx1[1])


def has_overlapping(idx1, idx2):
    if idx1[:2] == idx2[:2]:
        return True
    return not (idx1[0] > idx2[1] or idx2[0] > idx1[1])


def has_overlapping_nested(idx1, idx2):
    # True if idx1 and idx2 overlap, but neither is nested inside the other
    if idx1[:2] == idx2[:2]:
        return True
    if ((idx1[0] > idx2[1] or idx2[0] > idx1[1]) or is_nested(idx1, idx2)) and idx1 != idx2:
        return False
    return True


def greedy_search(spans, flat_ner=True):
    """Keep the highest-scoring spans that don't overlap; spans are (start, end, type, score)."""
    has_ov = has_overlapping if flat_ner else has_overlapping_nested
    kept = []
    for b in sorted(spans, key=lambda x: -x[-1]):
        if not any(has_ov(b[:-1], k) for k in kept):
            kept.append(b)
    return sorted(kept, key=lambda x: x[0])
