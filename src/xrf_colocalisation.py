"""
colocal.py — colocalization/correlation for XRF element maps.

One function per measure, all with the same calling convention:
    pearson_matrix(channels, elements)     -> (els, matrix)
    spearman_matrix(channels, elements)    -> (els, matrix)
    manders_matrix(channels, elements, presence_pct) -> (els, M1, M2, coverage)
    object_colocalization(points_a, points_b, r_max) -> dict

`channels` = dict el -> 2D array. Raw float maps use intensities;
bool masks / int label images are binarized (>0) and treated as areas.
So the SAME functions work on raw maps and on cluster/segmentation masks.

Batch / conditions:
    batch_similarity(sample_mats)   sample -> matrix  => sample x sample similarity
    mantel_p(mat_a, mat_b)          significance for one structure comparison
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.spatial import KDTree

__all__ = ['pearson_matrix', 'spearman_matrix', 'manders_matrix',
           'object_colocalization', 'plot_heatmap', 'plot_pair',
           'batch_similarity', 'mantel_p']


# ------------------------------------------------------------ one measure
def _stack(channels, elements):
    """(element list, float matrix [n, npix]) — labels/masks binarized."""
    els = [e for e in elements if e in channels]
    cols = []
    for e in els:
        ch = channels[e]
        if ch.dtype == bool or np.issubdtype(ch.dtype, np.integer):
            ch = (ch > 0).astype(np.float64)   # object layer -> area
        else:
            ch = np.clip(ch, 0, None).astype(np.float64)
        cols.append(ch.ravel())
    return np.stack(cols)


def pearson_matrix(channels, elements, roi=None):
    """Pearson: do intensities co-vary LINEARLY?
    Bright-pixel-sensitive; symmetric; no thresholds.
    roi: restrict to these pixels (mask/labels > 0) — outside pixels are
    EXCLUDED, not zeroed: zero-filling would add artificial (0,0)
    agreement and inflate the correlation by the ROI silhouette.
    Empty (constant) elements produce a nan row/column."""
    X = _stack(channels, elements)
    if roi is not None:
        X = X[:, roi.ravel() > 0]
    with np.errstate(invalid='ignore', divide='ignore'):
        C = np.corrcoef(X)
    return C


def spearman_matrix(channels, elements, roi=None):
    """Spearman: do the RANKS co-vary? Monotone, outlier-immune,
    invariant to gamma/log display transforms. Symmetric.
    roi: restrict to these pixels (excluded, not zeroed — see
    pearson_matrix for why zero-filling biases the result)."""
    X = _stack(channels, elements)
    if roi is not None:
        X = X[:, roi.ravel() > 0]
    ok = X.std(axis=1) > 0
    C = np.full((len(elements), len(elements)), np.nan)
    if ok.sum() > 1:
        R = spearmanr(X[ok].T, axis=0).statistic
        C[np.ix_(ok, ok)] = np.atleast_2d(R)
    return C


def manders_matrix(channels, elements, presence_pct=99.0, roi=None):
    """
    Manders: what fraction of A's signal lives where B is PRESENT?

    'Present' for raw maps = this element's own brightest
    (100 - presence_pct)% of pixels (per-element relative: same meaning
    for every element). presence_pct ignored for masks/labels:
    the mask itself is presence.

    roi: restrict everything (presence percentiles AND signal sums) to
    these pixels (mask/labels > 0). Do NOT premultiply maps by the mask:
    zero-filling changes the percentile semantics (with a small ROI the
    threshold silently drops to 0 and 'present' becomes 'any signal').

    Returns (els, M, coverage):
        M[i, j]  = fraction of i's (row) signal where j (column) is present.
        The classic M1/M2 pair for elements i, j is the mirrored pair
        M[i, j] (i's signal in j) and M[j, i] (j's signal in i).
        Values read as percentages of SIGNAL MASS, not area.
        coverage[el] = fraction of ROI pixels 'present' (sanity flag:
        pairs with both coverages < ~0.3% give noise-level Manders).
    """
    X = _stack(channels, elements)
    n = len(elements)
    rm = roi.ravel() > 0 if roi is not None else None

    presence = []
    for k in range(n):
        vals = X[k][rm] if rm is not None else X[k]
        thr = np.percentile(vals, presence_pct)
        p = X[k] > thr
        if rm is not None:
            p &= rm
        presence.append(p)

    M = np.full((n, n), np.nan)
    for i in range(n):
        tot_i = X[i][presence[i]].sum()
        for j in range(n):
            both = presence[i] & presence[j]
            if tot_i > 0:
                M[i, j] = X[i][both].sum() / tot_i
    n_roi = int(rm.sum()) if rm is not None else X.shape[1]
    coverage = {e: float(presence[k].sum() / n_roi)
                for k, e in enumerate(elements)}
    return M, coverage


# ------------------------------------------------------ punctate clusters
def object_colocalization(points_a, points_b, r_max=3.0):
    """Do particles of A and B coincide? (centroid KDTree, r_max = 'same
    particle' in px). Returns asymmetric coincidence fractions."""
    a, b = np.asarray(points_a, float), np.asarray(points_b, float)
    if len(a) == 0 or len(b) == 0:
        return {'n_a': len(a), 'n_b': len(b),
                'frac_a_with_b': np.nan, 'frac_b_with_a': np.nan,
                'median_dist': np.nan}
    da, _ = KDTree(b).query(a, k=1)
    db, _ = KDTree(a).query(b, k=1)
    return {'n_a': len(a), 'n_b': len(b),
            'frac_a_with_b': float((da <= r_max).mean()),
            'frac_b_with_a': float((db <= r_max).mean()),
            'median_dist': float(np.median(np.concatenate([da, db])))}


# ------------------------------------------------------------- plots
def plot_heatmap(mat, elements, title='', diverging=True,
                 vmin=None, vmax=None, fmt='{:.2f}', ax=None):
    """Element x element heatmap WITH the value printed in each square.
    diverging=True (Pearson/Spearman: red-blue, -1..1) or False
    (Manders/overlap: sequential, 0..1)."""
    import matplotlib.pyplot as plt
    n = len(elements)
    if ax is None:
        fig, ax = plt.subplots(figsize=(0.45 * n + 3, 0.45 * n + 2))
    else:
        fig = ax.figure
    vmin = (-1 if diverging else 0) if vmin is None else vmin
    vmax = 1 if vmax is None else vmax
    im = ax.imshow(mat, cmap='RdBu_r' if diverging else 'viridis',
                   vmin=vmin, vmax=vmax)
    for i in range(n):
        for j in range(n):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, fmt.format(v), ha='center', va='center',
                        fontsize=8,
                        color='k' if (diverging) or
                               (not diverging and v > 0.5) else 'w')
    ax.set_xticks(range(n)); ax.set_xticklabels(elements, rotation=90)
    ax.set_yticks(range(n)); ax.set_yticklabels(elements)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    return fig, ax


def plot_pair(channels, a, b, log=True, bins=128, ax=None):
    """The single-pair deep-dive: A vs B intensity scatter (log-log).
    Shows what no matrix cell can: correlation strength, saturation,
    the shared background floor, hotspot leverage."""
    import matplotlib.pyplot as plt
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
    else:
        fig = ax.figure
    x = np.clip(channels[a], 0, None).ravel()
    y = np.clip(channels[b], 0, None).ravel()
    if log:
        x, y = np.log1p(x), np.log1p(y)
    ax.hist2d(x, y, bins=bins, cmin=1, cmap='viridis')
    ax.set_xlabel(a); ax.set_ylabel(b)
    ax.set_title(f'{a} vs {b}' + (' (log1p)' if log else ''))
    return fig, ax

def split_matrix(upper, lower):
    """
    Combine two symmetric matrices into one: upper triangle from `upper`,
    mirrored lower triangle from `lower`, diagonal blank.
    Reading: for pair (i, j), the cell above the diagonal is `upper[i, j]`;
    the mirrored cell below is `lower` for the SAME pair.
    """
    U, L = np.asarray(upper, float), np.asarray(lower, float)
    M = U.copy()
    iu = np.triu_indices_from(M, k=1)
    il = np.tril_indices_from(M, k=-1)
    M[np.tril_indices_from(M, k=0)] = np.nan      # blank diagonal
    M[il] = L[il]
    return M

# ------------------------------------------------------- significance
def _crop_to_block_multiple(img, block_size):
    """Crop (never zero-pad) to a multiple of block_size — padding
    would let fake all-zero blocks land inside the domain after
    shuffling and contaminate the null distribution."""
    h, w = img.shape
    return img[: (h // block_size) * block_size,
               : (w // block_size) * block_size]


def _block_shuffle(img, block_size, rng):
    """Shuffle block_size x block_size tiles, vectorized. Preserves
    everything inside blocks (noise, cluster shapes, quantization),
    destroys only the large-scale arrangement."""
    h, w = img.shape
    nbh, nbw = h // block_size, w // block_size
    blocks = (img.reshape(nbh, block_size, nbw, block_size)
                 .transpose(0, 2, 1, 3)
                 .reshape(nbh * nbw, block_size, block_size))
    perm = rng.permutation(nbh * nbw)
    return (blocks[perm].reshape(nbh, nbw, block_size, block_size)
                        .transpose(0, 2, 1, 3)
                        .reshape(h, w))


def costes_p(map_a, map_b, block_size=8, iterations=500, seed=0):
    """
    Costes randomization test (Costes et al. 2004): is the real Pearson r
    between two maps higher than expected from randomly block-shuffled
    versions of map_b (map_a is never shuffled)?

    The block shuffle preserves LOCAL texture (noise, cluster shapes,
    quantization) while destroying the large-scale pairing — a far more
    honest null than pixel shuffling. block_size should be ~2-3x the
    typical structure scale: too small, blocks fragment structures
    (null too easy to beat); too large, structures stay intact
    (null too hard to beat). Try block_size in {8, 16, 32} on one
    pair and check p is stable.

    Returns (real_r, p_value, null_distribution). Plot the histogram
    with the real_r line yourself — that figure belongs in a paper.
    """
    rng = np.random.RandomState(seed)
    a = _crop_to_block_multiple(np.asarray(map_a, float), block_size)
    b = _crop_to_block_multiple(np.asarray(map_b, float), block_size)
    flat_a = a.ravel()
    centered_a = flat_a - flat_a.mean()
    std_a = centered_a.std()
    n = flat_a.size

    real_r = np.corrcoef(flat_a, b.ravel())[0, 1]

    null = np.empty(iterations)
    for i in range(iterations):
        sb = _block_shuffle(b, block_size, rng).ravel()
        cb = sb - sb.mean()
        null[i] = (centered_a @ cb) / (n * std_a * cb.std())
    p = (np.sum(null >= real_r) + 1) / (iterations + 1)
    return real_r, p, null


# ------------------------------------------------------------ selection
def pairs_above(elements, corr, threshold=0.25):
    """DataFrame of pairs with |r| >= threshold, strongest first."""
    rows = []
    n = len(elements)
    for i in range(n):
        for j in range(i + 1, n):
            v = corr[i, j]
            if np.isfinite(v) and abs(v) >= threshold:
                rows.append({'element_a': elements[i],
                             'element_b': elements[j], 'r': v})
    return pd.DataFrame(rows).sort_values('r', key=np.abs,
                                          ascending=False,
                                          ignore_index=True)


def lone_elements(elements, corr, threshold=0.25):
    """
    Elements with |r| < threshold against EVERY other element.
    Use to FLAG loners for review — do not auto-drop: an element that
    correlates with nothing may be the informative independent signal.
    Returns (lone, connected).
    """
    n = len(elements)
    lone, connected = [], []
    for i, el in enumerate(elements):
        others = [corr[i, j] for j in range(n) if j != i]
        (connected if others and
                   max(abs(v) for v in others if np.isfinite(v)) >= threshold
         else lone).append(el)
    return lone, connected


# ------------------------------------------------------------ batch
def _triu_vec(mat):
    """Upper triangle (k=1): matrix is symmetric, diagonal trivial."""
    m = np.asarray(mat, float)
    return m[np.triu_indices(m.shape[0], k=1)]


def _pair_corr(u, v):
    m = np.isfinite(u) & np.isfinite(v)
    if m.sum() > 2 and u[m].std() > 0 and v[m].std() > 0:
        return np.corrcoef(u[m], v[m])[0, 1]
    return np.nan


def batch_similarity(sample_mats, remove_mean=True):
    """
    Do element-relationship STRUCTURES agree across samples?

    sample_mats : dict sample -> (n_elements x n_elements) matrix
                  (from pearson_matrix / spearman_matrix)
    remove_mean : subtract the batch-mean structure first. Recommended:
        every sample shares an anatomy-driven base pattern which
        otherwise inflates all similarities toward ~0.8.

    Returns (samples, similarity_matrix).
    """
    samples = list(sample_mats)
    V = np.stack([_triu_vec(sample_mats[s]) for s in samples])
    if remove_mean:
        V = V - V.mean(axis=0, keepdims=True)
    S = np.array([[_pair_corr(V[i], V[j]) for j in range(len(V))]
                  for i in range(len(V))])
    return samples, S


def mantel_p(mat_a, mat_b, n_perm=1000, seed=0):
    """
    Significance of similarity between two correlation structures.
    Element-label permutation (NOT naive vector correlation: matrix
    entries are dependent — Ca-Zn and Ca-P share Ca — so the naive
    p-value is anticonservative).
    Returns (similarity, p).
    """
    rng = np.random.default_rng(seed)
    A = np.asarray(mat_a, float)
    obs = _pair_corr(_triu_vec(A), _triu_vec(mat_b))
    if not np.isfinite(obs):
        return obs, np.nan
    count = 0
    for _ in range(n_perm):
        p = rng.permutation(A.shape[0])
        sim = _pair_corr(_triu_vec(A[p][:, p]), _triu_vec(mat_b))
        if np.isfinite(sim) and abs(sim) >= abs(obs):
            count += 1
    return obs, (count + 1) / (n_perm + 1)


# ------------------------------------------------------------ usage
if __name__ == '__main__':
    # Independent measures — call whichever you want:
    #
    # els, pear  = pearson_matrix(maps, kept_elements)
    # _,   spear = spearman_matrix(maps, kept_elements)
    # els, M1, M2, cov = manders_matrix(maps, kept_elements, presence_pct=99)
    #
    # Same functions on cluster/segmentation masks:
    # masks = {el: labels[el] > 0 for el in kept_elements}
    # els, M1, M2, cov = manders_matrix(masks, kept_elements)
    #
    # Plots: annotated heatmaps for the overview, scatter for one pair.
    # fig, ax = plot_heatmap(spear, els, 'Spearman', diverging=True)
    # fig, ax = plot_heatmap(M1, els, 'M1 (row in col)', diverging=False)
    # fig, ax = plot_pair(maps, 'Fe', 'Zn')
    #
    # Batch:
    # mats = {s: spearman_matrix(maps_batch[s], kept_elements)[1]
    #         for s in maps_batch}
    # samples, S = batch_similarity(mats, remove_mean=True)
    # sim, p = mantel_p(mats['ctrl1'], mats['treated1'])
    print(__doc__)