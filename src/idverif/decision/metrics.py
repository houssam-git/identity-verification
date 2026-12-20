"""Métriques de vérification biométrique."""
import numpy as np
from sklearn.metrics import roc_curve

def eer(y, s):
    """Equal Error Rate et seuil correspondant."""
    fpr, tpr, thr = roc_curve(y, s); fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[i] + fnr[i]) / 2, thr[i]

def far_frr(y, s, t):
    """FAR et FRR pour le seuil t (accepté si score >= t)."""
    y, acc = np.asarray(y), np.asarray(s) >= t
    return acc[y == 0].mean(), (~acc[y == 1]).mean()

def best_acc_threshold(y, s):
    fpr, tpr, thr = roc_curve(y, s)
    P, N = (np.asarray(y) == 1).sum(), (np.asarray(y) == 0).sum()
    return thr[np.argmax(tpr * P + (1 - fpr) * N)]

def tenfold_accuracy(df, col):
    """Protocole LFW : seuil appris sur 9 folds, accuracy mesurée sur le 10e (moyenne, écart-type)."""
    accs = []
    for k in range(10):
        tr, te = df[df.fold != k], df[df.fold == k]
        t = best_acc_threshold(tr.same, tr[col])
        accs.append(((te[col] >= t) == (te.same == 1)).mean())
    return np.mean(accs), np.std(accs)

def threshold_at_far(y, s, target):
    """Seuil le plus bas dont le FAR reste <= target, et le TAR correspondant."""
    fpr, tpr, thr = roc_curve(y, s)
    i = np.searchsorted(fpr, target, side="right") - 1
    return thr[i], tpr[i]
