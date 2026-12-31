"""Patient-grouped cross-validation helpers (numpy only; the training loop is scripts/train_cv.py)."""
from __future__ import annotations

import numpy as np


def fold_masks(record_ids, folds):
    """(train_mask, held_out_mask) per fold over a beat-aligned `record_ids` array.

    A fold's held-out beats are its records' beats; everything else in `record_ids` trains, so records
    that are in no fold (e.g. CV_ALWAYS_TRAIN) train in every fold.
    """
    record_ids = np.asarray(record_ids)
    masks = []
    for fold in folds:
        held_out = np.isin(record_ids, fold)
        masks.append((~held_out, held_out))
    return masks


def stop_fold(k, n_folds):
    """The fold whose patients choose the stopping epoch of fold k's model (`--stop-on separate`): the next one. For
    the final model (k = n_folds) it is the last fold."""
    return n_folds - 1 if k == n_folds else (k + 1) % n_folds


def pool_oof(scores_by_fold, held_out_masks):
    """Pool each fold's held-out scores into one array aligned with the masks' beats.

    `scores_by_fold[k]` holds fold k's scores for its held-out beats, in beat order: one score per beat, or one
    row per beat (e.g. (n, 3) class probabilities). Returns (oof, covered): `oof` is NaN where no fold held the
    beat out, and `covered` marks the beats that have an OOF score.
    """
    n = len(held_out_masks[0])
    first = np.asarray(scores_by_fold[0], dtype=float)
    oof = np.full((n, *first.shape[1:]), np.nan)
    covered = np.zeros(n, dtype=bool)
    for scores, mask in zip(scores_by_fold, held_out_masks):
        scores = np.asarray(scores, dtype=float)
        if len(scores) != int(mask.sum()):
            raise ValueError(f"Fold has {int(mask.sum())} held-out beats but {len(scores)} scores")
        if (covered & mask).any():
            raise ValueError("A beat is held out by more than one fold")
        oof[mask] = scores
        covered |= mask
    return oof, covered


def final_epochs(best_epochs):
    """Epoch count for the final all-DS1 model: the median of the folds' best epochs, rounded half up."""
    return int(np.floor(np.median(best_epochs) + 0.5))


def draw_evenly(labels, groups, counts, rng):
    """Indices of `counts[c]` beats of each integer class c, drawn at random and spread as evenly over `groups`
    (patients) as their beats allow. Raises if a class has too few beats."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    drawn = []
    for c, need in enumerate(counts):
        by_group = [rng.permutation(np.flatnonzero((labels == c) & (groups == g))) for g in np.unique(groups)]
        # A beat's rank within its shuffled group: taking the lowest ranks first gives every group its turn.
        beats = np.concatenate(by_group)
        rank = np.concatenate([np.arange(len(b)) for b in by_group])
        if len(beats) < need:
            raise ValueError(f"class {c}: {need} beats needed, {len(beats)} available")
        drawn.append(beats[np.lexsort((rng.random(len(beats)), rank))[:need]])
    return np.concatenate(drawn)
