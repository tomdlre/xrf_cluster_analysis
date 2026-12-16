"""CellPose-based nuclei segmentation and cell typing for XRF images."""

import numpy as np
from pathlib import Path
from tifffile import imread
from cellpose import models, io, train
from cellpose import models
from skimage.segmentation import expand_labels

# Default model location, relative to this module (override with save_path/model_path).
_MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_NAME = "xrf_nuclei"
DEFAULT_MODEL_DIR = _MODULE_DIR / "models"
DEFAULT_MODEL_PATH = str(DEFAULT_MODEL_DIR / DEFAULT_MODEL_NAME)


#Training cellpose 3.1
def train_cellpose(raw_img_dir, annotation_dir, n_test = 15, epochs=250, learn_rate=1e-4, 
                   batch_size=8, model_name=DEFAULT_MODEL_NAME, save_path=None):
    """Train a custom cyto3 nuclei model from raw images + same-named label masks."""
    io.logger_setup()
    img_dir = Path(raw_img_dir)
    lbl_dir = Path(annotation_dir)

    if save_path is None:  # default to this module's models/ folder
        save_path = str(DEFAULT_MODEL_DIR)
        DEFAULT_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # load images and their label masks (same filename in both folders)
    img_files = sorted(img_dir.glob("*.tif*"))
    images, labels = [], []
    for f in img_files:
        images.append(imread(f))
        labels.append(imread(lbl_dir / f.name).astype(np.int32))

    # sanity check shapes; report nuclei count per image
    for f, im, lb in zip(img_files, images, labels):
        assert im.shape[:2] == lb.shape, f"shape mismatch: {f.name}"
        print(f.name, im.shape, "nuclei:", len(np.unique(lb)) - 1)

    # random train/test split (seeded for reproducibility)
    rng = np.random.default_rng(0)                 # change the seed for a different split
    test_idx = set(rng.choice(len(images), n_test, replace=False).tolist())
    train_images = [im for i, im in enumerate(images) if i not in test_idx]
    train_labels = [lb for i, lb in enumerate(labels) if i not in test_idx]
    test_images  = [im for i, im in enumerate(images) if i in test_idx]
    test_labels  = [lb for i, lb in enumerate(labels) if i in test_idx]

    print("\nTest images:", [img_files[i].name for i in sorted(test_idx)])
    print(f"{len(train_images)} train / {len(test_images)} test\n")

    # start from pretrained cyto3 weights
    model = models.CellposeModel(gpu=True, model_type="cyto3")
    return train.train_seg(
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


def segment_nuclei(img, flow_threshold=0.7, model_path = None, gpu=False):
    """Segment nuclei; uses local models/xrf_nuclei if present, else cyto3."""
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH
    if Path(model_path).exists():
        model = models.CellposeModel(gpu=gpu, pretrained_model=model_path)
    else:  # no local model -> fall back to stock cyto3
        print(f"[segment_nuclei] {model_path} not found; using pretrained 'cyto3'")
        model = models.CellposeModel(gpu=gpu, model_type="cyto3")

    labels_nuclei, flows, styles = model.eval(img, flow_threshold=flow_threshold)
    return labels_nuclei

def create_membrane_nuclei(labels_nuclei, expansion_size = 5, return_expanded = True):
    """Dilate nuclei by expansion_size px; the new ring is the membrane mask."""
    expanded_labels = expand_labels(labels_nuclei, distance=expansion_size)
    membrane_labels = expanded_labels - labels_nuclei   # ring outside original nucleus
    if return_expanded:
        return expanded_labels, membrane_labels
    else:
        return membrane_labels

#Analysis
def assign_cell_type(nuclei_df, cell_type_labels, label_map=None, centroid_col_y='x',
                    centroid_col_x='y'):
    """Map each nucleus's centroid onto cell_type_labels; add a 'Cell Type' column.

    label_map maps integer labels -> names, e.g. {0: 'Background', 1: 'Ductal', ...}.
    """
    df = nuclei_df.copy()    
    H, W = cell_type_labels.shape[:2]
    
    # convert to int indices, clipped to image bounds
    rows = np.array(df[centroid_col_y].values, dtype=np.int64).clip(0, H - 1)
    cols = np.array(df[centroid_col_x].values, dtype=np.int64).clip(0, W - 1)
    
    assert rows.ndim == 1
    assert cols.ndim == 1
    assert len(rows) == len(cols), "rows and cols have different lengths"
    
    labels = cell_type_labels[rows, cols].map(label_map)
    df.insert(5, 'Cell Type', labels)
    return df

