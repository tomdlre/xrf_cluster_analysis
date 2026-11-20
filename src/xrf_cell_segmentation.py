import os
import numpy as np
from pathlib import Path
from tifffile import imread
from skimage import measure
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pandas as pd
from cellpose import models, io, train, metrics
from cellpose import models
from cellpose import utils
from skimage.segmentation import expand_labels

#Training cellpose 3.1
def train_cellpose(raw_img_dir, annotation_dir, n_test = 15, epochs=250, learn_rate=1e-4, 
                   batch_size=8, model_name="xrf_nuclei", save_path=r"C:\\work\\projects\\bf_xrf\\src"):
    io.logger_setup()
    img_dir = Path(raw_img_dir)
    lbl_dir = Path(annotation_dir)

    # ---------- load ----------
    img_files = sorted(img_dir.glob("*.tif*"))
    images, labels = [], []
    for f in img_files:
        lbl_f = lbl_dir / f.name          # assumes same filename in both folders
        images.append(imread(f))
        labels.append(imread(lbl_f).astype(np.int32))

    # sanity checks
    for f, im, lb in zip(img_files, images, labels):
        assert im.shape[:2] == lb.shape, f"shape mismatch: {f.name}"
        print(f.name, im.shape, "nuclei:", len(np.unique(lb)) - 1)

    # ---------- random train/test split ----------
    rng = np.random.default_rng(0)                 # change the seed for a different split
    test_idx = set(rng.choice(len(images), n_test, replace=False).tolist())

    train_images = [im for i, im in enumerate(images) if i not in test_idx]
    train_labels = [lb for i, lb in enumerate(labels) if i not in test_idx]
    test_images  = [im for i, im in enumerate(images) if i in test_idx]
    test_labels  = [lb for i, lb in enumerate(labels) if i in test_idx]

    print("\nTest images:", [img_files[i].name for i in sorted(test_idx)])
    print(f"{len(train_images)} train / {len(test_images)} test\n")

    # ---------- train ----------
    model = models.CellposeModel(gpu=True, model_type="cyto3")

    model_path, train_losses, test_losses = train.train_seg(
        model.net,
        train_data=train_images, train_labels=train_labels,
        test_data=test_images,   test_labels=test_labels,
        channels=[0, 0],
        n_epochs=epochs,
        learning_rate=learn_rate,
        weight_decay=1e-4,
        batch_size=batch_size,
        model_name=model_name,
        save_path=save_path,
    )

#Segmentation
def segment_nuclei(img, flow_threshold=0.7, model_path = 'C:\\work\\projects\\bf_xrf\\src\\models\\xrf_nuclei', gpu=False):
    if model_path != None:
        model = models.CellposeModel(gpu=gpu, pretrained_model=model_path)
    else:
        model = models.CellposeModel(gpu=gpu, model_type='cyto3')

    labels_nuclei, flows, styles = model.eval(img, flow_threshold=flow_threshold)
    return labels_nuclei

def create_membrane_nuclei(labels_nuclei, expansion_size = 5, return_expanded = True):
    # Expand nuclei labels by a fixed distance
    expanded_labels = expand_labels(labels_nuclei, distance=expansion_size)
    membrane_labels = expanded_labels - labels_nuclei
    if return_expanded:
        return expanded_labels, membrane_labels
    else:
        return membrane_labels

#Analysis
def assign_cell_type(nuclei_df, cell_type_labels,
                                centroid_col_y='x',
                                centroid_col_x='y',
                                label_map=None):
    
    if label_map is None:
        label_map = {0: "Background", 1: "Ductal", 2: "Luminal", 3: "Stromal"}

    df = nuclei_df.copy()
    
    H, W = cell_type_labels.shape[:2]
    
    # Explicit numpy conversion — bypasses any pandas dtype weirdness
    rows = np.array(df[centroid_col_y].values, dtype=np.int64).clip(0, H - 1)
    cols = np.array(df[centroid_col_x].values, dtype=np.int64).clip(0, W - 1)
    
    assert rows.ndim == 1
    assert cols.ndim == 1
    assert len(rows) == len(cols), "rows and cols have different lengths"
    
    labels = cell_type_labels[rows, cols].map(label_map)
    df.insert(5, 'Cell Type', labels)
    return df

def save_nuclei_figure(df, cell_type_labels, nuclei_image, save_path=None, title=""):
    """One PNG: reference image + coloured label map overlay + nuclei dots."""

    fig, ax = plt.subplots(figsize=(9, 9))
    ref = nuclei_image
    # ── 1. Reference image (bottom layer) ──────────────────────
    if ref.ndim > 3:
        ref = ref[0, 0]
    elif ref.ndim == 3:
        ref = ref[0] if ref.shape[2] != 3 else ref

    if ref.ndim == 2:
        ax.imshow(ref, cmap='gray', alpha=0.55)
    else:
        ax.imshow(ref, alpha=0.55)

    # ── 2. Combined label map (semi-transparent overlay) ───────
    cmap = mcolors.ListedColormap(["#000000", "#e6194b", "#3cb44b", "#4363d8"])
    norm = mcolors.BoundaryNorm([0, 1, 2, 3, 4], cmap.N)
    ax.imshow(cell_type_labels, cmap=cmap, norm=norm, alpha=0.35)

    # ── 3. Nuclei dots ─────────────────────────────────────────
    COLORS = {
        "Ductal":     "#e6194b",
        "Luminal":    "#76ad83",
        "Stromal":    "#4363d8",
        "Background": "#999999",
    }
    for cell_type, color in COLORS.items():
        sub = df[df['Cell Type'] == cell_type]
        if sub.empty:
            continue
        ax.scatter(sub['y'], sub['x'],
                   c=color, s=18, label=cell_type,
                   edgecolors='k', linewidths=0.3, alpha=0.9, zorder=5)

    # ── 4. Polish ──────────────────────────────────────────────
    ax.set_axis_off()
    ax.set_title(title, fontsize=12)
    ax.legend(loc='upper right', framealpha=0.9, fontsize=9)
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved → {save_path}")

def build_cell_dataframe(labels_nuclei, labels_membrane,
                         element_maps, elements, pixel_area, cluster_labels= None,
                         index = None, save_path=None, cell_type_labels=None, label_map = None,
                         cluster_stats=True):
    """
    Build the complete per-cell dataframe for one sample/ROI.
    
    Includes:
      - Nucleus & cytoplasm morphology
      - Cell type assignment
      - Per-element intensity (mean + integrated) in nucleus and cytoplasm
      - Per-element cluster stats (count, mean area, mean intensity, integrated)
    
    Parameters
    ----------
    labels_nuclei : 2D int array
    labels_membrane : 2D int array (same labels as nuclei)
    cell_type_labels : 2D int array
    element_maps : dict {element: 2D array}
    elements : list of str
    cluster_labels : dict {element: 2D int array} or None
    index : dict with keys 'tissue', 'genotype', 'sample', 'roi'
    pixel_area : float (um2 per pixel)
    path : str (output directory for figure)
    cluster_stats : bool — whether to add cluster columns
    
    Returns
    -------
    df : DataFrame (one row per cell)
    """
    # ─── 1. Base morphology ───────────────────────────────────────────────
    nuc_morph = measure.regionprops(labels_nuclei)
    mem_morph = measure.regionprops(labels_membrane)
    
    rows = []
    for i, n in enumerate(nuc_morph):
        m = mem_morph[i]
        aspect = (n.axis_major_length / n.axis_minor_length
                  if n.axis_minor_length > 0 else np.nan)
        row = {
            'Cell #'              : n.label,
            'x'                   : n.centroid[0],
            'y'                   : n.centroid[1],
            'Nucleus area (um2)'  : n.area * pixel_area,
            'Nucleus shape (AR)'  : aspect,
            'Nucleus eccentricity': n.eccentricity,
            'Nucleus solidity'    : n.solidity,
            'Cytoplasm area (um2)': m.area * pixel_area,
        }

        if index is not None:                      # or len(index) > 0 if it might be an empty dict
            row.update({
                'Tissue'   : index['tissue'],
                'Genotype' : index['genotype'],
                'Sample'   : index['sample'],
                'ROI'      : index['roi'],
            })

        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # ─── 2. Cell type ─────────────────────────────────────────────────────
    if cell_type_labels is not None:
        df = assign_cell_type(df, cell_type_labels, label_map=label_map)
    
        # ─── 3. Per-element intensity stats ──────────────────────────────
    el_cols = {}
    for el in elements:
        if el not in element_maps:
            continue
        img = element_maps[el]
        
        props_n = measure.regionprops(labels_nuclei, img)
        props_m = measure.regionprops(labels_membrane, img)
        
        n_mean = np.array([p.mean_intensity for p in props_n])
        n_int  = n_mean * np.array([p.area for p in props_n]) * pixel_area
        m_mean = np.array([p.mean_intensity for p in props_m])
        m_int  = m_mean * np.array([p.area for p in props_m]) * pixel_area
        
        el_cols[f'Nucleus mean intensity ({el})']      = n_mean
        el_cols[f'Nucleus Integrated density ({el})']  = n_int
        el_cols[f'Cytoplasm mean intensity ({el})']    = m_mean
        el_cols[f'Cytoplasm Integrated density ({el})'] = m_int
    
    if el_cols:
        df = pd.concat([df, pd.DataFrame(el_cols)], axis=1)

    # ─── 4. Per-element cluster stats ────────────────────────────────
    cl_cols = {}
    if cluster_stats and cluster_labels is not None:
        for el in elements:
            if el not in cluster_labels:
                continue
            cl_labels = cluster_labels[el]
            if cl_labels is None or cl_labels.max() == 0:
                # No clusters for this element
                cl_cols[f'{el} clusters (n)']                  = 0
                cl_cols[f'{el} clusters mean area (um2)']      = np.nan
                cl_cols[f'{el} clusters mean intensity']       = np.nan
                cl_cols[f'{el} clusters integrated density']   = 0
                continue
            
            img = element_maps[el]
            cprops = measure.regionprops(cl_labels, img)
            
            # Assign each cluster to a nucleus by centroid
            H, W = labels_nuclei.shape
            nuc_ids = np.array([
                labels_nuclei[
                    min(int(p.centroid[0]), H - 1),
                    min(int(p.centroid[1]), W - 1)
                ]
                for p in cprops
            ])
            c_areas = np.array([p.area for p in cprops])
            c_int   = np.array([p.mean_intensity for p in cprops])
            c_integ = c_areas * c_int
            
            # Aggregate per nucleus
            cell_keys = df['Cell #'].values
            n_clu  = np.zeros(len(df), dtype=int)
            m_area = np.full(len(df), np.nan)
            m_int  = np.full(len(df), np.nan)
            t_integ = np.zeros(len(df))
            
            for nid in np.unique(nuc_ids):
                if nid == 0:
                    continue  # extracellular
                row_mask = (cell_keys == nid)
                if not row_mask.any():
                    continue
                in_clu = (nuc_ids == nid)
                n_clu[row_mask]   = in_clu.sum()
                m_area[row_mask]  = c_areas[in_clu].mean() * pixel_area
                m_int[row_mask]   = c_int[in_clu].mean()
                t_integ[row_mask] = c_integ[in_clu].sum()
            
            cl_cols[f'{el} clusters (n)']                  = n_clu
            cl_cols[f'{el} clusters mean area (um2)']      = m_area
            cl_cols[f'{el} clusters mean intensity']       = m_int
            cl_cols[f'{el} clusters integrated density']   = t_integ

    if cl_cols:
        df = pd.concat([df, pd.DataFrame(cl_cols)], axis=1)
    
    # ─── 5. Save figure ───────────────────────────────────────────────────
    try:
        if save_path is not None:
            save_nuclei_figure(
                df, cell_type_labels, element_maps.get('P', element_maps[elements[0]]),
                save_path=os.path.join(save_path, 'cell_types.png'),
                title=(f"{index['tissue']} | {index['genotype']} | "
                    f"{index['sample']} | {index['roi']}")
            )
    except Exception as e:
        print(f"  [warn] figure save failed: {e}")
    
    return df
