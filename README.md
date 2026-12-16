# XRF Cluster Analysis

A Python pipeline for analysing **X-ray fluorescence (XRF) elemental imaging** of biological samples. It loads per-element intensity maps, cleans them, measures element colocalisation, spatially clusters co-localised elemental signatures, segments nuclei with CellPose, and computes region / cluster statistics.

> **Status:** early-stage research code. Some modules (PCA in particular) are work-in-progress — see [Status](#status).

## What it does

The pipeline takes a set of per-element XRF images for one field of view and walks through:

1. **Preprocessing** – load each element's TIFF, smooth shot noise, remove slow spatial background, normalise / log-transform.
2. **Colocalisation** – pairwise Pearson / Spearman / Manders matrices between elements, with a block-shuffle significance test; select the elements that actually co-vary.
3. **Spatial clustering** – build a relative-contrast (texture) map and segment spatially coherent elemental-signature clusters via hysteresis thresholding.
4. **Morphology** – per-cluster area / intensity / eccentricity / solidity statistics and per-element "fingerprint" plots.
5. **Nuclei segmentation** – CellPose 3 to find nuclei, optionally dilate them into a membrane mask.
6. **Region statistics** – measure properties inside user-drawn ROIs (napari), assign regions to clusters, and measure paired structures such as nucleus–membrane pairs.
7. **PCA** *(WIP)* – reduce the correlated element set and rank components by spatial coherence (Moran's I).

## Repository layout

```text
xrf_cluster_analysis/
├── notebooks/
│   └── example_notebook.ipynb      # End-to-end example pipeline
├── src/
│   ├── preprocessing.py            # Load + clean per-element maps
│   ├── colocalisation.py           # Pearson/Spearman/Manders + significance
│   ├── spatial_clustering.py       # Texture-map clustering of signatures
│   ├── pca.py                      # PCA (work-in-progress)
│   ├── cell_segmentation.py        # CellPose nuclei segmentation + membranes
│   ├── roi_statistics.py           # Region/ROI statistics & paired regions
│   └── models/
│       └── xrf_nuclei/             # Local custom CellPose model (optional)
├── data/
│   └── test_samples/               # sample_1/sample_2/{roi1,roi2}/<element>.tif
├── requirements.txt
├── .gitignore
└── README.md
```

The notebook lives in `notebooks/` and reaches the analysis code in `src/` via `sys.path.insert(0, root / "src")`, where `root` is the repository root. So a normal clone resolves everything without any manual path edits.

## Installation

**1. Create an environment.** Python 3.10+ is recommended (CellPose 3 and napari both target recent Pythons).

```bash
conda create -n xrf python=3.11
conda activate xrf
pip install -r requirements.txt
```

> **Heavy dependencies.** The pipeline pulls in `napari` (GUI) and `cellpose` + `torch` (segmentation). These are large downloads; if you only want to run the statistics/clustering steps and skip visualisation/segmentation, you can install a lighter subset:
>
> ```bash
> pip install numpy pandas matplotlib seaborn scipy scikit-image scikit-learn tifffile
> ```

**2. (Optional) GPU for CellPose.** `cell_segmentation.segment_nuclei(..., gpu=True)` uses the GPU when available; otherwise it falls back to CPU automatically.

## Running the example notebook

1. Clone the repository:
   ```bash
   git clone https://github.com/tomdlre/xrf_cluster_analysis
   cd xrf_cluster_analysis
   ```
2. Open `notebooks/example_notebook.ipynb` (e.g. with VS Code, JupyterLab, or napari's built-in notebook support).
3. Point it at your data. By default the notebook reads from `data/test_samples/`. To use a different location, either edit the `DATA_DIR` cell or set the environment variable:
   ```bash
   export XRF_DATA=/path/to/your/sample     # (Linux/macOS)
   set XRF_DATA=C:\path\to\your\sample      # (Windows cmd)
   $env:XRF_DATA="C:\path\to\your\sample"    # (PowerShell)
   ```

## Data format

Each field of view is a folder of per-element TIFFs, one file per element:

```text
data/test_samples/
├── sample_1/
│   └── roi1/          # w<Ca>_0.tif, w<P>_0.tif, ...
└── sample_2/
    ├── roi1/
    └── roi2/
```

- Filenames follow `w<Element>_<line>.tif` (e.g. `wCa_0.tif`, `wP_0.tif`).
- The notebook globs for `*.tif` in the sample folder and derives the element list from the filenames, so any consistent per-element naming works.
- Set `XRF_DATA` to a single sample folder (`.../sample_1/roi1`) to analyse one field of view at a time.

## Modules

| Module | Purpose | Key functions |
| --- | --- | --- |
| `preprocessing.py` | Load + clean per-element maps | `load_element_maps`, `smooth`, `remove_spatial_background`, `normalize_robust`, `log_transform` |
| `colocalisation.py` | Pairwise element colocalisation + significance | `pearson_matrix`, `spearman_matrix`, `manders_matrix`, `object_colocalization`, `plot_heatmap`, `costes_p`, `pairs_above`, `lone_elements`, `batch_similarity`, `mantel_p` |
| `spatial_clustering.py` | Spatial clustering of elemental signatures | `texture_map`, `segment_element`, `segment_sample_clusters`, `segment_sample_batch`, `plot_morphology_overviews`, `plot_morphology_fingerprint` |
| `cell_segmentation.py` | CellPose-based nuclei + membrane segmentation | `train_cellpose`, `segment_nuclei`, `create_membrane_nuclei`, `assign_cell_type` |
| `roi_statistics.py` | Region / ROI statistics and paired regions | `get_region_mapping_pairs`, `assign_region`, `measure_region_properties`, `measure_cluster_statistics`, `measure_paired_regions` |
| `pca.py` *(WIP)* | PCA of correlated elements, ranked by spatial coherence | `run_pca`, `plot_pca_loadings`, `rank_pcs_by_spatial_coherence`, `compute_morans_i`, `view_pca_in_napari` |

### Notes on the more opinionated functions

- **`colocalisation.costes_p`** – block-shuffle randomisation test (Costes et al., 2004) for a Pearson r; returns `(real_r, p_value)`.
- **`spatial_clustering.segment_sample_clusters`** – segments every element in a sample using a texture map plus hysteresis thresholding; parallelised with `n_jobs`.
- **`cell_segmentation.segment_nuclei`** – uses the local model in `src/models/xrf_nuclei/` if present, otherwise falls back to CellPose's default `cyto3`.
- **`roi_statistics.measure_paired_regions`** – builds one row per nucleus–membrane pair; the two label images must have matching numbers of objects.

## Contact
Questions and bug reports: open an issue on [GitHub](https://github.com/tomdlre/xrf_cluster_analysis).
