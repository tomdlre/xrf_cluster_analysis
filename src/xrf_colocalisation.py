import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.spatial import cKDTree
from scipy.stats import pearsonr
from itertools import combinations
from tqdm import tqdm


#Co-localisation analysis, Pearson for correlation and Manders for co-occurence
def pearson_colocalization_matrix(processed, elements):
    """Pairwise Pearson correlation between element maps (global colocalization)."""
    valid = [e for e in elements if e in processed]
    n = len(valid)
    corr = np.zeros((n, n))
    for i, e1 in enumerate(valid):
        for j, e2 in enumerate(valid):
            corr[i, j] = np.corrcoef(processed[e1].ravel(), processed[e2].ravel())[0, 1]
    return valid, corr
 
 
def manders_coefficients(img_a, img_b, thresh_a=None, thresh_b=None):
    """
    Manders' overlap coefficients M1, M2: fraction of signal A that overlaps
    with signal B above threshold, and vice versa. Thresholds default to
    Otsu-like midpoint (0.5 on normalized [0,1] images) if not given.
    """
    ta = 0.5 if thresh_a is None else thresh_a
    tb = 0.5 if thresh_b is None else thresh_b
    mask_a = img_a > ta
    mask_b = img_b > tb
    m1 = img_a[mask_a & mask_b].sum() / (img_a[mask_a].sum() + 1e-9)
    m2 = img_b[mask_a & mask_b].sum() / (img_b[mask_b].sum() + 1e-9)
    return m1, m2

def calculate_manders_batch(processed, elements):
    valid = [e for e in elements if e in processed]
    all_results = []
    valid.sort()
    N_elements = len(valid)
    
    for i in range(N_elements):
        e1 = valid[i]
        for j in range(i + 1, N_elements):
            e2 = valid[j]

            img_a = processed[e1] 
            img_b = processed[e2]
            m1, m2 = manders_coefficients(img_a, img_b)
            all_results.append({
                    'Element_A': e1, 
                    'Element_B': e2, 
                    'M1 (A within B)': round(m1, 4), # A is contained by B
                    'M2 (B within A)': round(m2, 4)  # B is contained by A
                })
    results_df = pd.DataFrame(all_results)
    return results_df
 
def plot_colocalization_matrix(valid_elements, corr, out_path=None):
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(valid_elements)))
    ax.set_yticks(range(len(valid_elements)))
    ax.set_xticklabels(valid_elements)
    ax.set_yticklabels(valid_elements)
    for i in range(len(valid_elements)):
        for j in range(len(valid_elements)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="Pearson r")
    ax.set_title("Element co-localization (pixelwise correlation)")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
        return fig


def build_manders_matrix(manders_df, elements):
    """
    Build an asymmetric N x N matrix from the long-format Manders table:
    entry [i, j] = "fraction of element i's signal inside element j's
    footprint" — same row/column convention as the Pearson heatmap you
    already have, so the two can be read side by side directly (unlike
    Pearson r, this matrix is NOT symmetric — that asymmetry IS the point).
    """
    n = len(elements)
    idx = {el: i for i, el in enumerate(elements)}
    mat = np.full((n, n), np.nan)
    for _, row in manders_df.iterrows():
        i, j = idx[row['Element_A']], idx[row['Element_B']]
        mat[i, j] = row['M1 (A within B)']  # A within B
        mat[j, i] = row['M2 (B within A)']  # B within A
    return mat

def plot_manders_heatmap(manders_df, elements, out_path=None):
    """
    Full pairwise Manders matrix as a heatmap. Reading direction: cell
    [row, col] = "fraction of ROW element's signal found within COLUMN
    element's footprint." Compare a cell to its mirror across the diagonal
    to see symmetry at a glance (Cl-S should look similar in both
    directions; Ca-Zn should look very different).
    """
    mat = build_manders_matrix(manders_df, elements)
    fig, ax = plt.subplots(figsize=(0.5 * len(elements) + 3, 0.5 * len(elements) + 3))
    im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(elements)))
    ax.set_xticklabels(elements, rotation=90)
    ax.set_yticks(range(len(elements)))
    ax.set_yticklabels(elements)
    for i in range(len(elements)):
        for j in range(len(elements)):
            if not np.isnan(mat[i, j]):
                ax.text(j, i, f"{mat[i, j]:.4f}", ha='center', va='center',
                        fontsize=7, color='white' if mat[i, j] < 0.5 else 'black')
    fig.colorbar(im, label="Manders coefficient (row within column)")
    ax.set_title("Manders coefficients — row within column")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    return fig


def find_correlated_pairs(valid_elements, corr, threshold=0.25):
    """
    Return all element pairs whose pixelwise Pearson correlation is >=
    threshold (excluding the diagonal / self-pairs).
    """
    pairs = []
    n = len(valid_elements)
    for i in range(n):
        for j in range(i + 1, n):
            if corr[i, j] >= threshold:
                pairs.append((valid_elements[i], valid_elements[j], corr[i, j]))
    return pairs
 
def print_correlated_pairs(pairs):
    """
    Print one correlated element pair per line, sorted strongest first,
    e.g.:
        Fe - Zn: r = 0.62
        Ca - P : r = 0.41
    """
    if not pairs:
        print("No element pairs found above the threshold.")
        return
    sorted_pairs = sorted(pairs, key=lambda p: p[2], reverse=True)
    name_width = max(len(f"{a} - {b}") for a, b, _ in sorted_pairs)
    for el1, el2, r in sorted_pairs:
        label = f"{el1} - {el2}"
        print(f"{label:<{name_width}} : r = {r:.3f}")

 
def filter_correlated_elements(valid_elements, corr, threshold=0.25):
    """
    Keep only elements that are correlated (r >= threshold) with AT LEAST
    ONE other element; drop elements that show no meaningful spatial
    relationship with anything else in the panel. Diagonal (self-r = 1) is
    ignored so an element isn't "kept" just because it correlates with itself.
 
    Returns
    -------
    kept : list of element names to keep
    dropped : list of element names with no correlation >= threshold
    """
    n = len(valid_elements)
    kept, dropped = [], []
    for i, el in enumerate(valid_elements):
        others = [corr[i, j] for j in range(n) if j != i]
        if others and max(others) >= threshold:
            kept.append(el)
        else:
            dropped.append(el)
    return kept, dropped




#Costes test to validate the Pearson coefficients
def crop_to_block_multiple(img, block_size):
    """Crop (not pad) to the nearest multiple of block_size in each dimension."""
    h, w = img.shape
    h2, w2 = (h // block_size) * block_size, (w // block_size) * block_size
    return img[:h2, :w2]
 
 
def _vectorized_block_shuffle(img, block_size, rng):
    """
    Shuffle block_size x block_size tiles of img using reshape/transpose +
    fancy indexing only — no Python loop over blocks. img's dimensions must
    already be exact multiples of block_size (use crop_to_block_multiple first).
    This is the main speed fix vs. rebuilding the image with a nested
    double for-loop on every one of `iterations` repeats.
    """
    h, w = img.shape
    nbh, nbw = h // block_size, w // block_size
    blocks = (img.reshape(nbh, block_size, nbw, block_size)
                 .transpose(0, 2, 1, 3)
                 .reshape(nbh * nbw, block_size, block_size))
    perm = rng.permutation(nbh * nbw)
    shuffled = (blocks[perm].reshape(nbh, nbw, block_size, block_size)
                             .transpose(0, 2, 1, 3)
                             .reshape(h, w))
    return shuffled
 
 
def run_costes_test(map_a, map_b, block_size=8, iterations=500, display=False, random_state=0):
    """
    Costes randomization test: is the real Pearson r between map_a and
    map_b higher than expected from spatially block-shuffled versions of
    map_b alone (map_a is never shuffled — standard Costes procedure)?
 
    Fixes vs. the original version:
    - CROPS (not zero-pads) both maps to the nearest block_size multiple.
      The original zero-padded map_b, block-shuffled, then cropped back —
      but that lets zero-padded blocks land INSIDE the cropped region after
      shuffling, contaminating the null distribution with fake all-zero
      patches that don't exist in the real data. Cropping avoids
      introducing any values that weren't really there (at the cost of a
      few edge pixels, at most block_size-1 per side).
    - real_r is now computed on the SAME cropped domain as the null
      distribution (previously real_r used the full uncropped image while
      the null used the cropped/contaminated reconstruction — not quite
      apples-to-apples).
    - Block shuffling is fully vectorized (see _vectorized_block_shuffle)
      instead of a nested Python double for-loop rebuilding the image on
      every iteration.
    - map_a's mean/std are computed ONCE outside the loop, since map_a
      never changes across iterations — pearsonr() would otherwise
      recompute them from scratch on every single call.
    - p-value uses the standard +1 continuity correction
      ((count + 1) / (iterations + 1)), so it's never reported as exactly
      zero purely because no shuffle happened to exceed the real value in
      a finite sample.
    """
    rng = np.random.RandomState(random_state)
    map_a = crop_to_block_multiple(np.asarray(map_a, dtype=float), block_size)
    map_b = crop_to_block_multiple(np.asarray(map_b, dtype=float), block_size)
 
    flat_a = map_a.ravel()
    centered_a = flat_a - flat_a.mean()
    std_a = centered_a.std()
    n = flat_a.size
 
    real_r, _ = pearsonr(flat_a, map_b.ravel())
 
    null_distribution = np.empty(iterations)
    for i in range(iterations):
        shuffled_b = _vectorized_block_shuffle(map_b, block_size, rng).ravel()
        centered_b = shuffled_b - shuffled_b.mean()
        std_b = centered_b.std()
        null_distribution[i] = (centered_a @ centered_b) / (n * std_a * std_b)
 
    p_value = (np.sum(null_distribution >= real_r) + 1) / (iterations + 1)
 
    if display:
        plt.figure(figsize=(10, 6))
        plt.hist(null_distribution, bins=30, density=True, alpha=0.6,
                  label='Null distribution', color='gray')
        plt.axvline(real_r, color='red', linestyle='--', label=f'Real r = {real_r:.3f}')
        plt.title(f"Costes randomization: p = {p_value:.4f}")
        plt.xlabel("Pearson r")
        plt.ylabel("Density")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
 
    return real_r, p_value, null_distribution
 
 
def run_all_costes_tests(processed_maps, block_size=8, iterations=500, random_state=0, n_jobs=1):
    """
    Costes test for every unique element pair.
    n_jobs > 1 parallelizes across pairs with joblib (each pair is fully
    independent, so this is a safe, easy win if you have the cores) —
    falls back to sequential + tqdm automatically if joblib isn't
    installed or n_jobs=1.
    """
    elements = sorted(processed_maps.keys())
    pairs = list(combinations(elements, 2))
    print(f"Running Costes tests on {len(pairs)} unique pairs...")
 
    def _run(pair):
        e1, e2 = pair
        r_val, p_val, _ = run_costes_test(
            processed_maps[e1], processed_maps[e2],
            block_size=block_size, iterations=iterations, random_state=random_state,
        )
        return {'Pair': f"{e1}-{e2}", 'Pearson_r': r_val, 'p_value': p_val}
 
    if n_jobs != 1:
        try:
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=n_jobs)(delayed(_run)(p) for p in tqdm(pairs, desc="Costes testing"))
        except ImportError:
            print("joblib not installed — falling back to sequential "
                  "(pip install joblib to parallelize across pairs).")
            results = [_run(p) for p in tqdm(pairs, desc="Costes testing")]
    else:
        results = [_run(p) for p in tqdm(pairs, desc="Costes testing")]
 
    return pd.DataFrame(results)




#Object based co-localisation - how far are the clusters from each others
def get_spatial_proximity_stats(region_dict, element_a, element_b, min_area=10.0):
    """
    Calculates the distance from every hotspot of Element A to its 
    nearest neighbor in Element B.
    """
    if element_a not in region_dict or element_b not in region_dict:
        return None

    df_a = region_dict[element_a]
    df_b = region_dict[element_b]
    
    # Filter by area to ignore noise
    df_a_filtered = df_a[df_a['area'] >= min_area]
    df_b_filtered = df_b[df_b['area'] >= min_area]
    
    # We need at least 2 hotspots to calculate a meaningful distance
    if len(df_a_filtered) < 2 or len(df_b_filtered) < 2:
        return None

    coords_a = df_a_filtered[['centroid-0', 'centroid-1']].values
    coords_b = df_b_filtered[['centroid-0', 'centroid-1']].values

    # Build KDTree for fast nearest neighbor search
    tree_b = cKDTree(coords_b)
    distances, _ = tree_b.query(coords_a)

    return {
        "mean_dist": np.mean(distances),
        "std_dist": np.std(distances),
        "coords_a": coords_a,
        "coords_b": coords_b,
        "indices_b": _
    }

def generate_proximity_matrix(region_dict, min_area=10.0):
    """
    Iterates through all unique pairs of elements and builds a 
    FULL matrix containing both directions of proximity.
    """
    elements = sorted(list(region_dict.keys()))
    
    # Initialize a DataFrame full of NaN
    matrix = pd.DataFrame(np.nan, index=elements, columns=elements)

    # We use combinations to find unique pairs, then fill both directions
    for e1, e2 in combinations(elements, 2):
        stats_1_to_2 = get_spatial_proximity_stats(region_dict, e1, e2, min_area)
        stats_2_to_1 = get_spatial_proximity_stats(region_dict, e2, e1, min_area)
        
        if stats_1_to_2 and stats_2_to_1:
            # Fill both directions with their specific raw values
            matrix.at[e1, e2] = stats_1_to_2['mean_dist']
            matrix.at[e2, e1] = stats_2_to_1['mean_dist']
        else:
            # If one or both directions lack enough hotspots, they remain NaN
            pass
            
    return matrix

def plot_proximity_matrix(matrix, title="XRF Hotspot Proximity (Mean Distance)", out_path=None):
    """
    Plots a heatmap of the proximity matrix, masking the diagonal.
    """
    plot_df = matrix.copy()
    #np.fill_diagonal(plot_df, np.nan)

    plt.figure(figsize=(10, 8))
    
    # Using 'magma' - Low distance (proximity) is bright/hot
    sns.heatmap(plot_df, 
                  annot=True,        
                  fmt=".1f",         
                  cmap="RdBu_r",      
                  cbar_kws={'label': 'Mean Distance (pixels)'})

    plt.title(title, fontsize=15)
    plt.xlabel("Element B", fontsize=12)
    plt.ylabel("Element A", fontsize=12)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()