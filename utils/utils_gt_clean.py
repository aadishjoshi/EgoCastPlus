"""Cleaning of noisy 3D body annotations (Ego-Exo4D ego_pose/body), shared by stage 1 and stage 2.

Some manual annotations jump between frames: bones of several metres, joints swapping sides, whole takes
where most frames are broken (e.g. uniandes_dance_002_*). Cleaning detects outliers first and smooths after,
so a spike is removed instead of being spread over its neighbours:

  1. segments:  a frame-id jump > max_gap starts a new segment; nothing is filled or smoothed across it
  2. detect:    a joint is an outlier when
                  - temporal (Hampel): its distance to the rolling median of the joint (hampel_window frames,
                    two-sided) exceeds max(hampel_min, hampel_k * 1.4826 * rolling MAD), or
                  - torso anchor: its distance to the torso centre (median of shoulders and hips) deviates from the
                    take's median distance for that joint by more than max(center_abs, center_rel * median); catches
                    joints that stay wrong over many frames, which the rolling median follows, or
                  - bone length: a bone deviates from the take's median length by more than
                    max(bone_abs, bone_rel * median) and isn't explained by a torso-anchor outlier; blamed on a joint
                    whose bones (>= 2) are all off, else on the endpoint with the larger temporal residual
  3. mask:      outlier joints become unannotated; frames with > max_bad_joints outliers are masked entirely;
                takes where > drop_take of the frames have an outlier are dropped
  4. fill:      masked joints are linearly interpolated over gaps of <= max_fill frames (only where they were
                annotated: unannotated joints stay unannotated)
  4b. recheck: bones still off after masking and filling (e.g. blame went to the wrong endpoint) mask both
                endpoints, before smoothing
  5. smooth:    Savitzky-Golay (smooth_window, smooth_order) per joint over every run of annotated frames,
                two-sided, so no lag; runs shorter than smooth_window stay as they are

Works on the raw annotation dict of one take, in world coordinates (before translate_poses), so camera motion
doesn't enter the smoothing:
    {frame_id: [{"annotation3D": {joint_name: {"x", "y", "z", ...}}, ...}]}
Masked joints are removed from annotation3D (parse_skeleton then marks them not visible); kept joints get the
cleaned x/y/z, other fields untouched; filled joints get "filled": true.

Enable with "gt_clean": true (defaults) or {"<key>": value, ...} (overrides DEFAULTS) in a dataset block of the
options; null / absent leaves the annotations unchanged.
"""
import warnings

import numpy as np
from scipy.signal import savgol_filter

JOINT_NAMES = ['nose', 'left-eye', 'right-eye', 'left-ear', 'right-ear', 'left-shoulder', 'right-shoulder',
               'left-elbow', 'right-elbow', 'left-wrist', 'right-wrist', 'left-hip', 'right-hip', 'left-knee',
               'right-knee', 'left-ankle', 'right-ankle']
BONES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (11, 12), (5, 11), (6, 12), (5, 7), (7, 9), (6, 8), (8, 10),
         (11, 13), (13, 15), (12, 14), (14, 16)]
TORSO = [5, 6, 11, 12]  # shoulders and hips

DEFAULTS = {
    'max_gap': 15,          # video frames (30 fps; poses every 3rd frame): larger jumps start a new segment
    'hampel_window': 7,     # frames in the rolling median (odd)
    'hampel_k': 4.0,        # MAD multiplier
    'hampel_min': 0.2,      # [m] smallest distance to the rolling median that counts as an outlier
    'center_abs': 0.5,      # [m] torso-anchor tolerance (gross errors only: a fully extended limb stays within it) ...
    'center_rel': 0.5,      # ... or this fraction of the joint's median distance to the torso centre
    'bone_abs': 0.08,       # [m] bone-length tolerance ...
    'bone_rel': 0.4,        # ... or this fraction of the take's median bone length, whichever is larger
    'max_bad_joints': 6,    # frames with more outlier joints are masked entirely
    'drop_take': 0.5,       # drop the take when more than this fraction of its frames has an outlier (1: never)
    'max_fill': 3,          # interpolate masked joints over gaps of up to this many frames (0: off)
    'smooth_window': 5,     # Savitzky-Golay window in frames (odd; < 3: no smoothing)
    'smooth_order': 2,
}


def gt_clean_config(value):
    """Option value -> full config dict, or None when cleaning is off."""
    if not value:
        return None
    cfg = dict(DEFAULTS)
    if isinstance(value, dict):
        unknown = set(value) - set(DEFAULTS)
        if unknown:
            raise ValueError('unknown gt_clean keys: {}'.format(sorted(unknown)))
        cfg.update(value)
    return cfg


def _runs(mask):
    """(start, stop) of every run of True in a 1D bool array."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _rolling_nanmedian(x, window):
    """Centered rolling median over axis 0 ignoring NaN; x: T x ... -> same shape."""
    half = window // 2
    pad = np.full((half,) + x.shape[1:], np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(np.concatenate([pad, x, pad]), window, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN windows -> NaN
        return np.nanmedian(windows, axis=-1)


def bone_lengths(X):
    """T x 17 x 3 -> T x bones (NaN if an endpoint is unannotated)."""
    a, b = np.array(BONES).T
    return np.linalg.norm(X[:, a] - X[:, b], axis=-1)


def bone_medians(X):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmedian(bone_lengths(X), axis=0)


def bad_bones(X, median, cfg):
    """T x bones bool: bone length off the median by more than max(bone_abs, bone_rel * median)."""
    with np.errstate(invalid='ignore'):
        return np.abs(bone_lengths(X) - median) > np.maximum(cfg['bone_abs'], cfg['bone_rel'] * np.nan_to_num(median))


def detect_outliers(X, segment, cfg):
    """X: T x 17 x 3 (NaN = unannotated). Returns T x 17 bool, True for outlier joints."""
    T, J, _ = X.shape
    visible = ~np.isnan(X).any(-1)
    # temporal residual against the rolling median, per segment
    resid, mad = np.full((T, J), np.nan), np.full((T, J), np.nan)
    for s in np.unique(segment):
        idx = np.flatnonzero(segment == s)
        med = _rolling_nanmedian(X[idx], cfg['hampel_window'])
        resid[idx] = np.linalg.norm(X[idx] - med, axis=-1)
        mad[idx] = _rolling_nanmedian(resid[idx], cfg['hampel_window'])
    with np.errstate(invalid='ignore'):
        temporal = resid > np.maximum(cfg['hampel_min'], cfg['hampel_k'] * 1.4826 * np.nan_to_num(mad))

    # distance to the torso centre against the take's median for that joint
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        torso = X[:, TORSO]
        centre = np.where((~np.isnan(torso).any(-1)).sum(1)[:, None] >= 2, np.nanmedian(torso, axis=1), np.nan)
        dist = np.linalg.norm(X - centre[:, None], axis=-1)  # T x 17
        dist_median = np.nanmedian(dist, axis=0)
    with np.errstate(invalid='ignore'):
        anchor = np.abs(dist - dist_median) > np.maximum(cfg['center_abs'], cfg['center_rel'] * np.nan_to_num(dist_median))

    # bone lengths against the take's median
    a, b = np.array(BONES).T
    length = bone_lengths(X)  # T x bones, NaN if an endpoint is unannotated
    bad_bone = bad_bones(X, bone_medians(X), cfg)
    # bones touching a torso-anchor outlier are explained by it: don't blame their other endpoint
    bad_bone &= ~(anchor[:, a] | anchor[:, b])
    # a joint with >= 2 bones, all of them off, is the culprit
    degree = np.bincount(np.r_[a, b], minlength=J)
    bad_count = np.zeros((T, J), int)
    np.add.at(bad_count.T, a, bad_bone.T)
    np.add.at(bad_count.T, b, bad_bone.T)
    seen = np.zeros((T, J), int)
    bone_seen = ~np.isnan(length)
    np.add.at(seen.T, a, bone_seen.T)
    np.add.at(seen.T, b, bone_seen.T)
    bone = (degree >= 2) & (seen >= 2) & (bad_count == seen)
    # remaining bad bones: blame the endpoint that also moves more against its rolling median
    r = np.nan_to_num(resid, nan=-np.inf)
    for k, (i, j) in enumerate(BONES):
        t = np.flatnonzero(bad_bone[:, k] & ~bone[:, i] & ~bone[:, j])
        if len(t):
            blame_i = r[t, i] >= r[t, j]
            bone[t[blame_i], i] = True
            bone[t[~blame_i], j] = True
    return (temporal | anchor | bone) & visible


def clean_skeletons(frame_ids, X, cfg):
    """frame_ids: T ints (sorted), X: T x 17 x 3 world positions, NaN = unannotated.
    Returns (cleaned X with NaN for masked joints, or None when the take is dropped; filled T x 17 bool; stats)."""
    frame_ids = np.asarray(frame_ids)
    T = len(X)
    visible = ~np.isnan(X).any(-1)
    segment = np.concatenate([[0], np.cumsum(np.diff(frame_ids) > cfg['max_gap'])]) if T else np.zeros(0, int)
    outlier = detect_outliers(X, segment, cfg) if T else np.zeros((0, X.shape[1]), bool)
    frame_bad = outlier.any(1)
    frame_masked = outlier.sum(1) > cfg['max_bad_joints']
    stats = {'frames': T, 'joints': int(visible.sum()), 'outliers': int(outlier.sum()),
             'frames_with_outlier': int(frame_bad.sum()), 'frames_masked': int(frame_masked.sum()),
             'filled': 0, 'dropped': False}
    if T and frame_bad.mean() > cfg['drop_take']:
        stats['dropped'] = True
        return None, None, stats

    keep = visible & ~outlier & ~frame_masked[:, None]
    Y = np.where(keep[..., None], X, np.nan)
    filled = np.zeros_like(keep)
    segments = [(np.flatnonzero(segment == s), frame_ids[segment == s].astype(float)) for s in np.unique(segment)]
    # fill short gaps of masked (originally annotated) joints between two kept frames
    if cfg['max_fill'] > 0:
        for idx, t in segments:
            for j in range(X.shape[1]):
                for start, stop in _runs(~keep[idx, j]):
                    if 0 < start and stop < len(idx) and stop - start <= cfg['max_fill'] \
                            and visible[idx[start:stop], j].all():
                        lo, hi = idx[start - 1], idx[stop]
                        w = ((t[start:stop] - t[start - 1]) / (t[stop] - t[start - 1]))[:, None]
                        Y[idx[start:stop], j] = (1 - w) * Y[lo, j] + w * Y[hi, j]
                        filled[idx[start:stop], j] = True
    # final check before smoothing: a bone still off (blame went to the wrong endpoint, or a fill landed next
    # to an undetected outlier) masks both of its endpoints, so smoothing can't spread it
    residual = bad_bones(Y, bone_medians(X), cfg)
    a, b = np.array(BONES).T
    for k in np.flatnonzero(residual.any(0)):
        rows = residual[:, k]
        Y[rows, a[k]] = Y[rows, b[k]] = np.nan
        filled[rows, a[k]] = filled[rows, b[k]] = False
    stats['recheck_masked'] = int(residual.sum())
    # two-sided smoothing over every run of annotated frames
    if cfg['smooth_window'] >= 3:
        for idx, _ in segments:
            for j in range(X.shape[1]):
                for start, stop in _runs(~np.isnan(Y[idx, j]).any(-1)):
                    if stop - start >= cfg['smooth_window']:
                        Y[idx[start:stop], j] = savgol_filter(Y[idx[start:stop], j], cfg['smooth_window'],
                                                              cfg['smooth_order'], axis=0)
    stats['filled'] = int(filled.sum())
    stats['joints_kept'] = int((~np.isnan(Y).any(-1)).sum())
    return Y, filled, stats


def clean_annotation(anno, cfg):
    """Clean the raw annotation dict of one take in place (see module doc).
    Returns (anno, stats), anno = None when the take is dropped."""
    frames = sorted((f for f in anno if len(anno[f])), key=int)
    X = np.full((len(frames), len(JOINT_NAMES), 3), np.nan)
    for t, f in enumerate(frames):
        joints = anno[f][0]['annotation3D']
        for j, name in enumerate(JOINT_NAMES):
            if name in joints:
                X[t, j] = [joints[name]['x'], joints[name]['y'], joints[name]['z']]
    Y, filled, stats = clean_skeletons([int(f) for f in frames], X, cfg)
    if Y is None:
        return None, stats
    for t, f in enumerate(frames):
        joints = anno[f][0]['annotation3D']
        for j, name in enumerate(JOINT_NAMES):
            if np.isnan(Y[t, j]).any():
                joints.pop(name, None)
            else:
                joint = joints.setdefault(name, {})
                joint['x'], joint['y'], joint['z'] = (float(v) for v in Y[t, j])
                if filled[t, j]:
                    joint['filled'] = True
    return anno, stats


def summarize_stats(stats):
    """One line over the stats of every take."""
    if not stats:
        return 'gt_clean: no takes'
    total = {k: sum(s.get(k, 0) for s in stats) for k in ('frames', 'joints', 'outliers', 'frames_with_outlier',
                                                         'frames_masked', 'filled', 'joints_kept',
                                                         'recheck_masked')}
    dropped = [s for s in stats if s['dropped']]
    kept_joints = sum(s['joints'] for s in stats if not s['dropped'])
    return ('gt_clean: {} takes ({} dropped, {:,d} frames), outlier joints {:,d} / {:,d} ({:.2%}), frames with an '
            'outlier {:.2%}, frames masked {:,d}, joints filled {:,d}, bones masked by the recheck {:,d}, annotated '
            'joints kept {:.2%} of the kept takes'
            .format(len(stats), len(dropped), sum(s['frames'] for s in dropped), total['outliers'], total['joints'],
                    total['outliers'] / max(1, total['joints']), total['frames_with_outlier'] / max(1, total['frames']),
                    total['frames_masked'], total['filled'], total['recheck_masked'],
                    total['joints_kept'] / max(1, kept_joints)))
