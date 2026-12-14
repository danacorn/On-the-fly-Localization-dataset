"""Streaming activity-threshold sweep, with angular matching inside each frame."""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def as_array(value):
    if hasattr(value, 'detach'):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def targets(labels):
    doa = as_array(labels['doa']).swapaxes(-2, -1)
    occupancy = as_array(labels['vad_sources'])
    if occupancy.ndim == 4:
        occupancy = occupancy.mean(axis=2)  # dense legacy labels
    return doa, occupancy


def _vectors(angles):
    polar, azimuth = np.moveaxis(angles, -1, 0)
    return np.stack((np.sin(polar)*np.cos(azimuth), np.sin(polar)*np.sin(azimuth),
                     np.cos(polar)), axis=-1)


class ThresholdSweep:
    """Accumulate counts over scenes. Accept radians (colatitude, azimuth) and probabilities.

    Direction error is the mean over correctly detected pairs. Association is a
    TP-weighted Jaccard overlap between GT and predicted slots within a recording.
    """
    def __init__(self, thresholds, gt_threshold, angle_gate_deg, objective='mdr_far_l2'):
        self.thresholds = np.asarray(thresholds, dtype=float)
        if (self.thresholds.ndim != 1 or not self.thresholds.size or
                not ((self.thresholds >= 0) & (self.thresholds <= 1)).all() or
                len(np.unique(self.thresholds)) != len(self.thresholds)):
            raise ValueError('thresholds must be a nonempty list of distinct probabilities')
        if not 0 <= gt_threshold <= 1 or not 0 < angle_gate_deg <= 180:
            raise ValueError('gt_threshold must be in [0,1] and angle_gate_deg in (0,180]')
        if objective not in ('mdr_far_l2', 'max_f1'):
            raise ValueError('objective must be mdr_far_l2 or max_f1')
        self.gt_threshold = gt_threshold
        self.angle_gate_deg = angle_gate_deg
        self.objective = objective
        self.sums = np.zeros((len(self.thresholds), 7), dtype=np.float64)
        self.frames = self.scenes = 0

    def update_batch(self, predictions, labels):
        self.update(predictions['doa'], predictions['activity'], *targets(labels))

    def update(self, pred_doa, pred_activity, gt_doa, gt_activity):
        p, pv, g, gv = map(as_array, (pred_doa, pred_activity, gt_doa, gt_activity))
        if (p.ndim != 4 or g.ndim != 4 or p.shape[-1] != 2 or g.shape[-1] != 2 or
                p.shape[:-1] != pv.shape or g.shape[:-1] != gv.shape or
                p.shape[:2] != g.shape[:2] or not all(p.shape[:2])):
            raise ValueError(f'Expected aligned DOA [B,T,S,2] and activity [B,T,S]: '
                             f'pred {p.shape}/{pv.shape}, target {g.shape}/{gv.shape}')
        if any(not np.isfinite(a).all() for a in (p, pv, g, gv)):
            raise ValueError('Non-finite DOA or activity')
        if any(np.any((a < 0) | (a > 1)) for a in (pv, gv)):
            raise ValueError('Activities must be in [0,1]; convert logits to probabilities')
        if any(np.any((a[...,0] < -1e-5) | (a[...,0] > np.pi+1e-5)) for a in (p,g)):
            raise ValueError('DOA component 0 must be local colatitude in radians [0,pi]')
        g_unit = _vectors(g.astype(np.float64))
        p_unit = _vectors(p.astype(np.float64))
        distance = np.degrees(np.arccos(np.clip(g_unit @ p_unit.swapaxes(-1, -2), -1, 1)))
        for angles, reference, activity in zip(distance, gv, pv):
            self._scene(angles, reference, activity)

    def _scene(self, angles, reference, activity):
        active_gt = reference > np.float32(self.gt_threshold)
        active_pred = activity[None] > self.thresholds.astype(np.float32)[:, None, None]
        num_gt = active_gt.sum(axis=-1)
        num_pred = active_pred.sum(axis=-1)
        # Per-recording counts must be reset when source identities change.
        match_counts = np.zeros((len(self.thresholds), reference.shape[-1], activity.shape[-1]), dtype=int)
        angle_sum = np.zeros(len(self.thresholds))
        for frame, gt_mask in enumerate(active_gt):
            gt_ids = np.flatnonzero(gt_mask)
            if not len(gt_ids):
                continue
            # Thresholds that activate the same source slots need one assignment.
            masks, inverse = np.unique(active_pred[:, frame], axis=0, return_inverse=True)
            for m, mask in enumerate(masks):
                pred_ids = np.flatnonzero(mask)
                if not len(pred_ids):
                    continue
                cost = angles[frame][np.ix_(gt_ids, pred_ids)]
                outside = cost > self.angle_gate_deg
                # Lexicographic: maximize in-gate matches, then minimize angle.
                penalty = 181.0 * (min(cost.shape) + 1)
                i, j = linear_sum_assignment(np.where(outside, penalty, cost))
                valid = ~outside[i, j]
                i, j = i[valid], j[valid]
                indices = np.flatnonzero(inverse == m)
                match_counts[indices[:,None],gt_ids[i],pred_ids[j]] += 1
                angle_sum[indices] += cost[i,j].sum()
        tp = match_counts.sum(axis=(1,2))
        gt_frames = active_gt.sum(axis=0)[None,:,None]
        pred_frames = active_pred.sum(axis=1)[:,None,:]
        union = gt_frames + pred_frames - match_counts
        assoc_numerator = (match_counts.astype(float)**2 / np.maximum(1,union)).sum(axis=(1,2))
        self.sums += np.column_stack((tp, num_pred.sum(axis=-1)-tp, num_gt.sum()-tp, angle_sum,
                                      np.abs(num_pred-num_gt).sum(axis=-1),
                                      (num_pred == num_gt).sum(axis=-1), assoc_numerator))
        self.frames += len(angles)
        self.scenes += 1

    def result(self):
        if not self.scenes:
            raise ValueError('Evaluation received zero scenes')
        rows = []
        for threshold, sums in zip(self.thresholds, self.sums):
            tp, fp, fn = map(int, sums[:3])
            gt = tp + fn
            md = fn / gt if gt else None
            fa = fp / gt if gt else None
            f1 = 2*tp/max(1, 2*tp+fp+fn)
            score = (1-f1 if self.objective == 'max_f1' else
                     math.hypot(md,fa) if gt else None)
            rows.append(dict(threshold=float(threshold), score=score, TP=tp, FP=fp, FN=fn,
                             ACC=tp/gt if gt else None, MDR=md, FAR=fa, F1=f1,
                             precision=tp/max(1,tp+fp), MAE_deg=sums[3]/tp if tp else None,
                             count_MAE=sums[4]/self.frames, count_accuracy=sums[5]/self.frames,
                             AssA=sums[6]/tp if tp else None))
        # For equal scores choose the first threshold in configured order.
        selected = min(rows, key=lambda r: math.inf if r['score'] is None else r['score'])
        metrics = {k:v for k,v in selected.items() if k not in ('threshold','score')}
        return dict(threshold=selected['threshold'], score=selected['score'], metrics=metrics,
                    scenes=self.scenes, frames=self.frames, sweep=rows)


def make_validation_sweep(config):
    return ThresholdSweep(**config['validation'])
