import numpy as np
import napari
from napari.utils import Colormap
import colorsys

#Display with napari, colormaps and such
def generate_element_colors(n, saturation=0.85, value=0.95):
    """
    Generate n visually distinct, evenly-spaced colors (as RGB 0-1 tuples)
    regardless of how many elements you have. Uses evenly spaced hues around
    the color wheel so colors stay distinguishable even for n > 10.
    """
    colors = []
    for i in range(n):
        hue = i / n  # evenly spaced around the wheel
        rgb = colorsys.hsv_to_rgb(hue, saturation, value)
        colors.append(rgb)
    return colors
 
 
def make_napari_colormap(rgb, name):
    """
    Build a napari Colormap that goes from black/transparent to the given
    color, so each element channel behaves like a proper single-color LUT
    (needed for additive blending to show clean color mixing).
    """
    return Colormap([[0, 0, 0, 0], [*rgb, 1]], name=name)


def view_in_napari(maps_dict, elements, label_img=None, hotspots=None,
                    hotspot_element=None):
    """
    Open element maps as separate, toggleable layers in napari, each with
    its own automatically generated, distinct color (so N elements always
    get N visually distinguishable colors, however many there are).
 
    Parameters
    ----------
    maps_dict : dict
        {element: 2D array} — pass either raw_maps or processed maps.
    elements : list
        Order in which to add layers (also controls stacking order and
        which hue each element gets).
    label_img : 2D int array, optional
        Output of cluster_pixels() — added as a napari Labels layer.
    hotspots : (N, 2) array, optional
        Output of detect_hotspots() — added as a napari Points layer.
    hotspot_element : str, optional
        Name for the hotspot points layer (e.g. "Fe hotspots").
    """
    if napari is None:
        raise ImportError(
            "napari is not installed. Install it with:\n"
            "    pip install napari[all]\n"
            "or, if you're in a notebook: pip install napari[all] PyQt5"
        )
 
    viewer = napari.Viewer()
 
    valid_elements = [el for el in elements if el in maps_dict]
    colors = generate_element_colors(len(valid_elements))
 
    for el, rgb in zip(valid_elements, colors):
        cmap = make_napari_colormap(rgb, name=f"{el}_cmap")
        
        #lo, hi = percentile_contrast_limits(maps_dict[el])
        viewer.add_image(
            maps_dict[el],
            name=el,
            colormap=cmap,
            #contrast_limits=(lo, hi),  # display-only stretch, doesn't touch data
            blending="additive",  # lets you overlay multiple elements and see both
        )
 
    if label_img is not None:
        viewer.add_labels(label_img, name="clusters")
 
    if hotspots is not None and len(hotspots) > 0:
        name = f"{hotspot_element} hotspots" if hotspot_element else "hotspots"
        viewer.add_points(hotspots, name=name, size=8, face_color="white",
                           border_color="black")
 
    return viewer



def percentile_contrast_limits(img, low_pct=1, high_pct=99.5):
    """
    Compute display contrast limits (lo, hi) from percentiles WITHOUT
    modifying the underlying data. Use this for napari's `contrast_limits=`
    or matplotlib's `vmin`/`vmax` — it stretches how the image *looks*
    while keeping true relative intensities intact for any downstream
    quantification (colocalization, clustering, etc).
    high_pct defaults higher (99.5) than the old hard-clip version (99) so
    genuine hotspots are less likely to get lumped in with the ceiling.
    """
    lo, hi = np.percentile(img, [low_pct, high_pct])
    hi = max(hi, lo + 1e-9)
    return float(lo), float(hi)
