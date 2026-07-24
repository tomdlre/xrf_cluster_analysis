import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import napari
from napari.utils import Colormap

#Principal component analysis (PCA)
def run_pca(processed, elements, n_components=None):
    """
    Run PCA across the (already filtered, correlated) elements, treating
    every pixel as a vector of element intensities. This is a standard
    exploratory step for multi-element imaging: instead of assuming a fixed
    number of discrete regions (like KMeans clustering), PCA finds
    continuous, orthogonal combinations of elements that explain the most
    shared spatial variance. PC1 often captures the dominant co-varying
    signal (e.g. general tissue density/thickness effects), while PC2+
    frequently separate distinct elemental associations that KMeans might
    lump together or split apart depending on n_clusters.
 
    Returns
    -------
    pc_maps : dict {"PC1": 2D array, "PC2": 2D array, ...}
    loadings : 2D array, shape (n_elements, n_components)
        How much each element contributes to each PC (like a correlation
        of that element with the component).
    explained_variance_ratio : 1D array
        Fraction of total variance captured by each PC.
    valid : list of element names, in the same row order as `loadings`
    """
    valid = [e for e in elements if e in processed]
    stack = np.stack([processed[e] for e in valid], axis=-1)
    h, w, n_el = stack.shape
    X = stack.reshape(-1, n_el)
 
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
 
    n_components = n_components or n_el
    pca = PCA(n_components=n_components)
    scores = pca.fit_transform(X_scaled)
 
    pc_maps = {
        f"PC{i + 1}": scores[:, i].reshape(h, w) for i in range(n_components)
    }
    loadings = pca.components_.T  # shape (n_elements, n_components)
    return pc_maps, loadings, pca.explained_variance_ratio_, valid

def plot_pca_loadings(valid_elements, loadings, explained_variance_ratio, out_path=None):
    """Heatmap of how much each element contributes to each principal component."""
    n_components = loadings.shape[1]
    fig, ax = plt.subplots(figsize=(1.2 * n_components + 2, 0.4 * len(valid_elements) + 2))
    im = ax.imshow(loadings, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_yticks(range(len(valid_elements)))
    ax.set_yticklabels(valid_elements)
    ax.set_xticks(range(n_components))
    ax.set_xticklabels(
        [f"PC{i + 1}\n({v * 100:.1f}%)" for i, v in enumerate(explained_variance_ratio)]
    )
    for i in range(len(valid_elements)):
        for j in range(n_components):
            ax.text(j, i, f"{loadings[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, label="Loading")
    ax.set_title("PCA loadings (which elements drive each component)")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    return fig
 
 
def matplotlib_to_napari_colormap(name="RdBu_r", n=256):
    """
    Build a diverging napari Colormap from a matplotlib colormap (PCA scores
    can be negative, so a single-color LUT like the element channels doesn't
    make sense here — we want blue-white-red style diverging colors).
    """
    mpl_cmap = plt.get_cmap(name, n)
    colors = mpl_cmap(np.linspace(0, 1, n))
    return Colormap(colors, name=name)
 
 
def view_pca_in_napari(pc_maps, viewer=None):
    """
    Add each PC score map as its own diverging-colormap layer, with
    contrast limits set symmetrically around zero (since 0 = "average",
    positive/negative = deviating in opposite elemental directions).
    Pass an existing napari viewer to add these alongside element layers,
    or leave viewer=None to open a fresh one.
    """
    if napari is None:
        raise ImportError(
            "napari is not installed. Install it with:\n"
            "    pip install napari[all]\n"
        )
    if viewer is None:
        viewer = napari.Viewer()
 
    diverging_cmap = matplotlib_to_napari_colormap("RdBu_r")
 
    for name, pc_map in pc_maps.items():
        limit = np.percentile(np.abs(pc_map), 99.5)
        viewer.add_image(
            pc_map,
            name=name,
            colormap=diverging_cmap,
            contrast_limits=(-limit, limit),
            visible=False,  # keep off by default; toggle on one PC at a time
        )
    return viewer



#Moran's I spatial autocorrelation
def compute_morans_i(img, connectivity=4):
    """
    Spatial autocorrelation (Moran's I) for a 2D array, using immediate
    pixel neighbors as the spatial weight definition (rook adjacency,
    connectivity=4: up/down/left/right; connectivity=8 adds diagonals).
 
    Implemented via array shifting rather than a full pairwise weight
    matrix — O(n) instead of O(n^2), which matters since a full weight
    matrix for a 500x500 image would be 250,000 x 250,000.
 
    Returns a value roughly in [-1, 1]:
        near +1  -> strong positive spatial autocorrelation (neighboring
                    pixels similar; spatially coherent structure)
        near  0  -> no spatial structure (random speckle, i.e. noise-like)
        negative -> checkerboard-style anti-correlation (rare in real signal)
    """
    x = np.asarray(img, dtype=float)
    dev = x - x.mean()
    denominator = np.sum(dev ** 2)
    if denominator == 0:
        return 0.0  # constant image, no variance to correlate
 
    numerator, weight_total = 0.0, 0
    # horizontal neighbors
    numerator += np.sum(dev[:, :-1] * dev[:, 1:]) * 2
    weight_total += dev[:, :-1].size * 2
    # vertical neighbors
    numerator += np.sum(dev[:-1, :] * dev[1:, :]) * 2
    weight_total += dev[:-1, :].size * 2
    if connectivity == 8:
        numerator += np.sum(dev[:-1, :-1] * dev[1:, 1:]) * 2
        weight_total += dev[:-1, :-1].size * 2
        numerator += np.sum(dev[:-1, 1:] * dev[1:, :-1]) * 2
        weight_total += dev[:-1, 1:].size * 2
 
    n = x.size
    return (n / weight_total) * (numerator / denominator)
 
 
def rank_pcs_by_spatial_coherence(pc_maps, explained_variance_ratio, connectivity=4):
    """
    Compute Moran's I for every PC score map and compare that ranking to
    the plain explained-variance ranking — the two can (and, per PC1 here,
    do) disagree, and the disagreement itself is the useful signal.
 
    Returns a DataFrame with columns: PC, variance_ratio, morans_i, sorted
    by morans_i descending (most spatially real first).
    """
    rows = []
    for i, (name, pc_map) in enumerate(pc_maps.items()):
        rows.append({
            "PC": name,
            "variance_ratio": explained_variance_ratio[i],
            "morans_i": compute_morans_i(pc_map, connectivity=connectivity),
        })
    df = pd.DataFrame(rows).sort_values("morans_i", ascending=False).reset_index(drop=True)
 
    variance_rank = df.sort_values("variance_ratio", ascending=False)["PC"].tolist()
    coherence_rank = df["PC"].tolist()
    if variance_rank[:3] != coherence_rank[:3]:
        print("Note: top-3 PCs by explained variance and by spatial coherence "
              "DIFFER — the highest-variance components aren't necessarily the "
              "most spatially real ones.")
        print(f"  By variance:   {variance_rank[:3]}")
        print(f"  By coherence:  {coherence_rank[:3]}")
 
    return df
 
 
def plot_variance_vs_coherence(coherence_df, out_path=None):
    """
    Scatter of explained variance vs. Moran's I per PC — components in the
    top-right (high variance AND high spatial coherence) are your most
    trustworthy signal; components with high variance but low coherence
    are variance-heavy noise/artifacts (a likely home for PC1-type effects).
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(coherence_df["variance_ratio"] * 100, coherence_df["morans_i"], s=60)
    for _, row in coherence_df.iterrows():
        ax.annotate(row["PC"], (row["variance_ratio"] * 100, row["morans_i"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=9)
    ax.set_xlabel("Explained variance (%)")
    ax.set_ylabel("Moran's I (spatial coherence)")
    ax.set_title("Which PCs are real spatial structure vs. variance-heavy noise?")
    ax.axhline(0, color="gray", linestyle="--", alpha=0.3)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=150)
    return fig