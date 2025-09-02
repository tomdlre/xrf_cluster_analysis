from stardist.models import StarDist2D
from stardist.data import test_image_nuclei_2d
from stardist.plot import render_label
from csbdeep.utils import normalize
import os
from os import path
from matplotlib import pyplot as plt
from skimage import measure, color, io, morphology, filters, segmentation, transform, util, exposure
from skimage import img_as_float
from skimage.exposure import rescale_intensity
from skimage.segmentation import mark_boundaries, expand_labels
from sklearn.cluster import DBSCAN, KMeans
from sklearn import metrics
import numpy as np
import pandas as pd
from csbdeep.io import save_tiff_imagej_compatible
import seaborn as sns
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from matplotlib.transforms import IdentityTransform
import glob
import re
import napari

import holoviews as hv
import hvplot.pandas

import dask.array as da
from dask.diagnostics import ProgressBar
import dask.dataframe as dd
import tensorflow as tf

from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
from collections import Counter
import dask
from dask import delayed

from qtpy.QtWidgets import QLabel, QSizePolicy
from qtpy.QtCore import Qt, QPoint
from magicgui import magicgui

os.environ["CUDA_VISIBLE_DEVICES"] = "0"


print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
model = StarDist2D(None, '2D_versatile_fluo_copy', basedir='.')


def log_img(img):
    #c = np.exp(-5)
    #img = img_as_float(img)
    #log_image = np.log(img + c)
    c = 255/(np.log(1 + np.max(img))) 
    log_image = c * np.log(1 + img) 
    
    # Specify the data type. 
    log_image = np.array(log_image, dtype = np.uint16) 
    log_image = log_image - log_image.mean()
    log_image[log_image<0] = 0
    thresh = log_image > 0
    element_img = np.zeros_like(log_image, dtype=img.dtype)
    element_img[thresh] = log_image[thresh]
    
    return element_img

@delayed
def run_clustering(X):
    sil_score_max = -1  # Minimum possible score
    best_n_clusters = 0

    for n_clusters in range(3, 6):
        model = KMeans(n_clusters=n_clusters, init='k-means++', max_iter=100, n_init=1)
        labels = model.fit_predict(X)
        sil_score = silhouette_score(X, labels)

        if sil_score > sil_score_max:
            sil_score_max = sil_score
            best_n_clusters = n_clusters

    return best_n_clusters

def measure_number_cluster(image, num_runs = 100):
    # Assuming element_img is defined somewhere in your code

    # Number of times to run the experiment
    

    # Create a list of delayed tasks
    tasks = [run_clustering(image) for _ in range(num_runs)]

    # Compute the results in parallel
    best_clusters_list = dask.compute(*tasks)

    # Determine the most frequent number of clusters
    most_frequent_clusters = Counter(best_clusters_list).most_common(1)[0][0]
    #print("The most frequent best number of clusters is %i" % most_frequent_clusters)
    return most_frequent_clusters

def measure_clusters_properties(img, num_clusters, display=False):
    c = np.exp(-5)
    
    # Apply K-Means clustering
    kmeans = KMeans(n_clusters=num_clusters, init='k-means++')
    kmeans.fit(img) #.reshape(-1, 1)

    # Get cluster labels
    k_labels = kmeans.labels_
    for label in set(k_labels):
        cluster_indices = np.where(k_labels == label)[0]
        cluster_size = len(cluster_indices)

        if cluster_size <= max_cluster_size:
            # Collect cluster points
            cluster_coords = np.unravel_index(cluster_indices, img.shape)
            cluster_positions[label] = np.column_stack(cluster_coords)


    # Prepare data for Napari
    points_list = []
    for cluster_id, positions in cluster_positions.items():
        points_list.append(positions)
        

    # If there are points to display, concatenate them into a single array
    if points_list:
        all_points = np.vstack(points_list)
    else:
        all_points = np.empty((0, 2))

    # Create a mask for the segmented points
    mask = np.zeros_like(img, dtype=bool)
    for point in all_points:
        mask[tuple(point)] = True

    # Overlay the mask on the original image
    segmented_img = np.zeros_like(img)#element_img.copy()
    segmented_img[mask] = 1 #element_img[mask]#.max()  # Highlight segmented pixels

    k_props = measure.regionprops_table(segmented_img, np.exp(img)+c, properties=['label', 'area', 'mean_intensity'])

    k_df = pd.DataFrame(k_props)
    #df_background['element'] = key
    #df_background['region'] = 'non_cellular'
    #df_background = df_background.rename(columns={'area': 'cluster_sizes', 'mean_intensity': 'cluster_intensities', 'label': 'num_clusters'})

    # Extract cluster information
    cluster_centers = kmeans.cluster_centers_
    cluster_sizes = np.bincount(k_labels)

    # Calculate mean intensity for each cluster
    #cluster_intensities = np.array([np.exp(img[k_labels == i].mean())+c for i in range(num_clusters)])

    # Print cluster information
    if display:
        print("number of clusters: ", num_clusters)
        for i in range(num_clusters):
            print(f"Cluster {i}:")
            #print(f"  Center: {cluster_centers[i]}")
            print(f"  Size: {cluster_sizes[i]}")
     #       print(f"  Mean Intensity: {cluster_intensities[i]}")

    # Define a maximum size threshold for clusters
    #print(k_df)

    # Extract cluster positions and calculate intensity and size
    cluster_positions = {}


    max_cluster_size = 2000  # Adjust this threshold as needed

    for label in set(k_labels):
        cluster_indices = np.where(k_labels == label)[0]
        cluster_size = len(cluster_indices)

        if cluster_size <= max_cluster_size:
            # Collect cluster points
            cluster_coords = np.unravel_index(cluster_indices, img.shape)
            cluster_positions[label] = np.column_stack(cluster_coords)


    # Prepare data for Napari
    points_list = []
    for cluster_id, positions in cluster_positions.items():
        points_list.append(positions)
        

    # If there are points to display, concatenate them into a single array
    if points_list:
        all_points = np.vstack(points_list)
    else:
        all_points = np.empty((0, 2))

    # Create a mask for the segmented points
    mask = np.zeros_like(img, dtype=bool)
    for point in all_points:
        mask[tuple(point)] = True

    # Overlay the mask on the original image
    segmented_img = np.zeros_like(img)#element_img.copy()
    segmented_img[mask] = 1 #element_img[mask]#.max()  # Highlight segmented pixels

    labeled_img = measure.label(segmented_img.astype('int16'), connectivity=2)
    cluster_properties = measure.regionprops_table(labeled_img, properties=('label', 'area'))
    df_cluster = pd.DataFrame(cluster_properties)
    df_filtered = df_cluster[df_cluster['area'] > 2]

    mask = np.isin(labeled_img, df_filtered['label'].values)
    filtered = labeled_img.copy()
    filtered[~mask] = 0

    return filtered

def measure_clusters_properties_v2(img, num_clusters, raw_img):
    # Apply K-Means clustering
    kmeans = KMeans(n_clusters=num_clusters, init='k-means++')
    kmeans.fit(img.reshape(-1, 1))
    # Extract cluster positions and calculate intensity and size
    cluster_positions = {}

    # Define a maximum size threshold for clusters
    max_cluster_size = 10000  # Adjust this threshold as needed
    # Get cluster labels
    k_labels = kmeans.labels_
    cluster_sizes = np.bincount(k_labels)
    for label in set(k_labels):
        cluster_indices = np.where(k_labels == label)[0]
        cluster_size = len(cluster_indices)
        
        if cluster_size <= max_cluster_size:
            # Collect cluster points
            cluster_coords = np.unravel_index(cluster_indices, img.shape)
            cluster_positions[label] = np.column_stack(cluster_coords)


    # Prepare data for Napari
    points_list = []
    for cluster_id, positions in cluster_positions.items():
        points_list.append(positions)
        
    # If there are points to display, concatenate them into a single array
    if points_list:
        all_points = np.vstack(points_list)
    else:
        all_points = np.empty((0, 2))

    # Create a mask for the segmented points
    mask = np.zeros_like(img, dtype=bool)
    for point in all_points:
        mask[tuple(point)] = True

    # Overlay the mask on the original image
    segmented_img = np.zeros_like(img) #element_img.copy()
    segmented_img[mask] = 1 #element_img[mask]#.max()  # Highlight segmented pixels

    k_space_labels = measure.label(segmented_img, connectivity=2)
    k_props = measure.regionprops_table(k_space_labels, raw_img, properties=['label', 'area', 'mean_intensity', 'centroid'])
    k_df = pd.DataFrame(k_props)
    filtered_k_df = k_df[(k_df['area']>1) ] #& (k_df['mean_intensity']>(np.exp(element_img)+c).mean())
    mask = np.isin(k_space_labels, filtered_k_df)
    filtered_image = np.zeros_like(k_space_labels)
    filtered_image[mask] = k_space_labels[mask]

    return filtered_image, filtered_k_df

def preprocess_xrf(filename, image_dict, keys):
    
    img = io.imread(filename)
    
    if any(x in filename for x in keys):
        matching_key = next(x for x in keys if x in filename)
        if matching_key == 'wP_':
            #normalized_image = exposure.rescale_intensity(img, in_range=(0, 255), out_range=(0, 1))
            #img = util.img_as_uint(normalized_image) 
            nuclei = img - img.min()
            labels, _ = model.predict_instances(normalize(nuclei))
            df_nuclei = pd.DataFrame(measure.regionprops_table(label_image=labels, intensity_image=img, properties=('label', 'area', 'mean_intensity')))
            df_nuclei_filtered = df_nuclei[(df_nuclei['mean_intensity']>img.mean()+img.std()) & (df_nuclei['area']>100)]

            mask = np.isin(labels, df_nuclei_filtered)

            # Apply the mask to the original image or labels
            nuclei_filtered = np.zeros_like(labels)
            nuclei_filtered[mask] = labels[mask]
            
            expanded_labels = expand_labels(nuclei_filtered, distance=15)
            membrane_labels = expanded_labels - nuclei_filtered
            
            image_dict[matching_key.replace('w', '').replace('_', '')] = {}
            image_dict[matching_key.replace('w', '').replace('_', '')]['nuclei_labels'] = nuclei_filtered
            image_dict[matching_key.replace('w', '').replace('_', '')]['expanded_labels'] = expanded_labels
            image_dict[matching_key.replace('w', '').replace('_', '')]['membrane_labels'] = membrane_labels
        
        elif matching_key == 'wCl_':
            tissue_img = log_img(img)
            tissue_threshold = tissue_img > 0
            image_dict[matching_key.replace('w', '').replace('_', '')] = {}
            image_dict[matching_key.replace('w', '').replace('_', '')]['tissue_initial'] = img
            image_dict[matching_key.replace('w', '').replace('_', '')]['tissue_threshold'] = tissue_threshold
        
        else:    
            element_img = log_img(img)
            nb_cluster = measure_number_cluster(element_img)
            c = 255/(np.log(1 + np.max(img))) 
            clustered_image, cluster_df = measure_clusters_properties_v2(element_img, nb_cluster, img)
            # Find the corresponding key in filename
            matching_key = next(x for x in keys if x in filename)
            key = matching_key.replace('w', '').replace('_', '')
            image_dict[key] = {}
            image_dict[key]['raw_data'] = img
            image_dict[key]['log_image'] = element_img
            image_dict[key]['cluster'] = clustered_image
            image_dict[key]['dataframe'] = cluster_df
            

    return image_dict
    
def create_df(labels, image_dict):
    # Initialize a list to store the results
    results = []
    c = np.exp(-5)
    # Iterate over each nucleus
    for key, image in image_dict.items():
        for nucleus in measure.regionprops(labels, image['log_image']):
            # Get the bounding box of the nucleus
            element_img = image['log_image']
            min_row, min_col, max_row, max_col = nucleus.bbox

            cluster_element = image['cluster']
            
            # Extract the cluster labels within the nucleus bounding box
            nucleus_clusters = cluster_element[min_row:max_row, min_col:max_col]

            # Get unique cluster labels within the nucleus
            unique_clusters = np.unique(nucleus_clusters)
            unique_clusters = unique_clusters[unique_clusters > 0]  # Exclude background

            # Initialize lists to store cluster sizes and intensities
            cluster_sizes = []
            cluster_intensities = []

            # Iterate over each unique cluster label
            for cluster_label in unique_clusters:
                # Get the size of the cluster
                cluster_size = np.sum(nucleus_clusters == cluster_label)
                cluster_sizes.append(cluster_size)

                # Calculate the intensity of the cluster (assuming intensity_img is the original intensity image)
                cluster_intensity = np.mean(np.exp(element_img[min_row:max_row, min_col:max_col][nucleus_clusters == cluster_label]) - c)
                cluster_intensities.append(cluster_intensity)

            # Store the results for the current nucleus
            results.append({
                'nucleus_label': nucleus.label,
                'element': key,
                'num_clusters': len(unique_clusters),
                'cluster_sizes': cluster_sizes,
                'cluster_intensities': cluster_intensities,
                'average_element_intensity': nucleus.intensity_mean
            })

    df_results = pd.DataFrame(results)
    return df_results
    
def create_df_outside_nuclei(labels, image_dict):
    # Initialize a list to store the results
    results = []

    # Create a background mask (True for background, False for nuclei)
    background_mask = (labels == 0)

    # Iterate over each element in the image dictionary
    for key, image in image_dict.items():
        cluster_element = image['cluster']
        element_img = image['log_image']

        # Extract the cluster labels within the background
        background_clusters = cluster_element[background_mask]

        # Get unique cluster labels within the background
        unique_clusters = np.unique(background_clusters)
        unique_clusters = unique_clusters[unique_clusters > 0]  # Exclude background

        # Initialize lists to store cluster sizes and intensities
        cluster_sizes = []
        cluster_intensities = []

        # Iterate over each unique cluster label
        for cluster_label in unique_clusters:
            # Get the size of the cluster
            cluster_size = np.sum(background_clusters == cluster_label)
            cluster_sizes.append(cluster_size)

            # Calculate the intensity of the cluster
            cluster_intensity = np.mean(element_img[background_mask][background_clusters == cluster_label])
            cluster_intensities.append(cluster_intensity)

        # Store the results for the background
        results.append({
            'element': key,
            'num_clusters': len(unique_clusters),
            'cluster_sizes': cluster_sizes,
            'cluster_intensities': cluster_intensities,
        })

    df_results = pd.DataFrame(results)
    return df_results

def flatten_df(df, location):
    # Flatten the cluster_sizes lists
    flat_cluster_sizes = [item for sublist in df['cluster_sizes'] for item in sublist]
    flat_cluster_intensities = [item for sublist in df['cluster_intensities'] for item in sublist]
    elements = [df['element'][i] for i in range(len(df)) for _ in df['cluster_sizes'][i]]

    # Create a new DataFrame
    df_flat = pd.DataFrame({'element': elements, 'cluster_size': flat_cluster_sizes, 'cluster_intensity': flat_cluster_intensities, 'location': location})
    return df_flat

def create_combined_df(image_dict, sample):
    # Initialize a list to store the results
    df_nuclei = []
    df_membrane = []
    df_background = []
    nuclei_image_dict = image_dict.pop('P', None)
    tissue_image_dict = image_dict.pop('Cl', None)
    c = np.exp(-5)
    #nuclei_image_dict = image_dict['P']
    #del image_dict['P']

    labels_nuclei = nuclei_image_dict['nuclei_labels']
    labels_membrane = nuclei_image_dict['membrane_labels']
    labels_background = nuclei_image_dict['expanded_labels']

    tissue_threshold = tissue_image_dict['tissue_threshold']
    tissue_labels = measure.label(tissue_threshold, connectivity=2)
    tissue_props = measure.regionprops_table(tissue_labels, properties=['area'])

    tissue_table = pd.DataFrame(tissue_props)
    tissue_area = tissue_table[tissue_table['area']>20].sum()

    # Iterate over each element in the image dictionary
    for key, image in image_dict.items():
        cluster_element = image['cluster']
        element_img = image['log_image']

        # Process nuclei
        for nucleus in measure.regionprops(labels_nuclei, element_img):
            # Get the bounding box of the nucleus
            min_row, min_col, max_row, max_col = nucleus.bbox

            # Extract the cluster labels within the nucleus bounding box
            nucleus_clusters = cluster_element[min_row:max_row, min_col:max_col]

            # Get unique cluster labels within the nucleus
            unique_clusters = np.unique(nucleus_clusters)
            unique_clusters = unique_clusters[unique_clusters > 0]  # Exclude background

            # Initialize lists to store cluster sizes and intensities
            cluster_sizes = []
            cluster_intensities = []

            # Iterate over each unique cluster label
            for cluster_label in unique_clusters:
                # Get the size of the cluster
                cluster_size = np.sum(nucleus_clusters == cluster_label)
                cluster_sizes.append(cluster_size)

                # Calculate the intensity of the cluster
                cluster_intensity = np.mean(np.exp(element_img[min_row:max_row, min_col:max_col][nucleus_clusters == cluster_label]) - c)
                cluster_intensities.append(cluster_intensity)

            # Store the results for the current nucleus
            df_nuclei.append({
                'label': nucleus.label,
                'element': key,
                'region': 'nuclei',
                'num_clusters': len(unique_clusters),
                'cluster_sizes': cluster_sizes,
                'cluster_intensities': cluster_intensities,
                'average_element_intensity': nucleus.intensity_mean
            })

        # Process membrane
        for nucleus in measure.regionprops(labels_membrane, element_img):
            # Get the bounding box of the nucleus
            min_row, min_col, max_row, max_col = nucleus.bbox

            # Extract the cluster labels within the nucleus bounding box
            nucleus_clusters = cluster_element[min_row:max_row, min_col:max_col]

            # Get unique cluster labels within the nucleus
            unique_clusters = np.unique(nucleus_clusters)
            unique_clusters = unique_clusters[unique_clusters > 0]  # Exclude background

            # Initialize lists to store cluster sizes and intensities
            cluster_sizes = []
            cluster_intensities = []

            # Iterate over each unique cluster label
            for cluster_label in unique_clusters:
                # Get the size of the cluster
                cluster_size = np.sum(nucleus_clusters == cluster_label)
                cluster_sizes.append(cluster_size)

                # Calculate the intensity of the cluster
                cluster_intensity = np.mean(np.exp(element_img[min_row:max_row, min_col:max_col][nucleus_clusters == cluster_label]) - c)
                cluster_intensities.append(cluster_intensity)

            # Store the results for the current nucleus
            df_membrane.append({
                'label': nucleus.label,
                'element': key,
                'region': 'membrane',
                'num_clusters': len(unique_clusters),
                'cluster_sizes': cluster_sizes,
                'cluster_intensities': cluster_intensities,
                'average_element_intensity': nucleus.intensity_mean
            })

        # Process background
        # Extract the cluster labels within the background
        # Create a background mask (True for background, False for nuclei)
        
        background_mask = (labels_background == 0)
        background_clusters = cluster_element[background_mask]

        #background_labels = measure.label(background_clusters, connectivity=2)
        #background_props = measure.regionprops_table(background_labels, np.exp(element_img)+c, properties=['label', 'area', 'mean_intensity'])

        #df_background = pd.DataFrame(background_props)
        #df_background['element'] = key
        #df_background['region'] = 'non_cellular'
        #df_background = df_background.rename(columns={'area': 'cluster_sizes', 'mean_intensity': 'cluster_intensities', 'label': 'num_clusters'})
        # Get unique cluster labels within the background
        unique_clusters = np.unique(background_clusters)
        unique_clusters = unique_clusters[unique_clusters > 0]  # Exclude background

        # Initialize lists to store cluster sizes and intensities
        cluster_sizes = []
        cluster_intensities = []

        # Iterate over each unique cluster label
        for cluster_label in unique_clusters:
            # Get the size of the cluster
            cluster_size = np.sum(background_clusters == cluster_label)
            cluster_sizes.append(cluster_size)

            # Calculate the intensity of the cluster
            cluster_intensity = np.mean(np.exp(element_img[min_row:max_row, min_col:max_col]) - c)
            cluster_intensities.append(cluster_intensity)

        # Store the results for the background
        df_background.append({
            'element': key,
            'region': 'non_cellular',
            'num_clusters': len(unique_clusters),
            'cluster_sizes': cluster_sizes,
            'cluster_intensities': cluster_intensities,
        })
    
    df_nuclei = pd.DataFrame(df_nuclei)
    df_membrane = pd.DataFrame(df_membrane)
    df_background = pd.DataFrame(df_background)

    df_flat_nuclei = flatten_df(df_nuclei, 'nuclei')
    df_flat_membrane = flatten_df(df_membrane, 'membrane')
    df_flat_non_cellular = flatten_df(df_background, 'non_cellular')
    
    df_results = pd.concat([df_flat_nuclei, df_flat_membrane, df_flat_non_cellular])
    df_results['sample'] = sample
    df_results['tissue_area'] = tissue_area.area

    df_nuclei['sample'] = sample
    df_membrane['sample'] = sample
    df_background['sample'] = sample
    return df_results, df_nuclei, df_membrane, df_background, nuclei_image_dict

def combine_results(image_dict, sample):
    # Initialize a list to store the results
    df_nuclei = []
    df_membrane = []
    df_background = []
    nuclei_image_dict = image_dict.pop('P', None)
    tissue_image_dict = image_dict.pop('Cl', None)
    #c = np.exp(-5)

    labels_nuclei = nuclei_image_dict['nuclei_labels']
    labels_membrane = nuclei_image_dict['membrane_labels']
    labels_background = nuclei_image_dict['expanded_labels']

    tissue_threshold = tissue_image_dict['tissue_threshold']
    tissue_labels = measure.label(tissue_threshold, connectivity=2)

    # Iterate over each element in the image dictionary
    for key, image in image_dict.items():
        element_raw_data = image['raw_data']
        element_img = image['log_image']
        temp = image['dataframe'].copy()

        tissue_props = measure.regionprops_table(tissue_labels, element_raw_data, properties=['area', 'mean_intensity'])
        tissue_table = pd.DataFrame(tissue_props)
        tissue_area_table = tissue_table[tissue_table['area']>20]#.sum()
        tissue_area = tissue_area_table['area'].sum()
        tissue_mean_intensity = tissue_area_table['mean_intensity'].mean()

        # Process nuclei
        for nucleus in measure.regionprops(labels_nuclei, element_img):
            # Get the bounding box of the nucleus
            min_row, min_col, max_row, max_col = nucleus.bbox

            temp_nuclei = temp[(min_row<temp['centroid-0']) & (temp['centroid-0']<max_row) & (min_col<temp['centroid-1']) &(temp['centroid-1']<max_col)]
            num_clusters = temp_nuclei.shape[0]
            if num_clusters == 0:
                cluster_sizes = []
                cluster_intensities = []
            else:
                cluster_sizes = temp_nuclei['area'].values
                cluster_intensities = temp_nuclei['mean_intensity'].values
            # Store the results for the current nucleus
            df_nuclei.append({
                'label': nucleus.label,
                'element': key,
                'region': 'nuclei',
                'num_clusters': num_clusters,
                'cluster_sizes': cluster_sizes,
                'cluster_intensities': cluster_intensities,
                'average_element_intensity': nucleus.intensity_mean
            })
            byebyerows = temp_nuclei.index
            temp = temp.drop(byebyerows, axis=0)

        # Process membrane
        for nucleus in measure.regionprops(labels_membrane, element_img):
            # Get the bounding box of the membrane
            min_row, min_col, max_row, max_col = nucleus.bbox

            temp_membrane = temp[(min_row<temp['centroid-0']) & (temp['centroid-0']<max_row) & (min_col<temp['centroid-1']) & (temp['centroid-1']<max_col)]
            num_clusters = temp_membrane.shape[0]
            if num_clusters == 0:
                cluster_sizes = []
                cluster_intensities = []
            else:
                cluster_sizes = temp_membrane['area'].values
                cluster_intensities = temp_membrane['mean_intensity'].values
            # Store the results for the current nucleus
            df_membrane.append({
                'label': nucleus.label,
                'element': key,
                'region': 'membrane',
                'num_clusters': num_clusters,
                'cluster_sizes': cluster_sizes,
                'cluster_intensities': cluster_intensities,
                'average_element_intensity': nucleus.intensity_mean
            })
            byebyerows = temp_membrane.index
            temp = temp.drop(byebyerows, axis=0)

        # Process background
        # Extract the cluster labels within the background
        # Create a background mask (True for background, False for nuclei)
        
        num_clusters = temp.shape[0]
        if num_clusters == 0:
            cluster_sizes = []
            cluster_intensities = []
        else:
            cluster_sizes = temp['area'].values
            cluster_intensities = temp['mean_intensity'].values
        df_background.append({
                'label': 1000,
                'element': key,
                'region': 'non_cellular',
                'num_clusters': num_clusters,
                'cluster_sizes': cluster_sizes,
                'cluster_intensities': cluster_intensities,
                'average_element_intensity': tissue_mean_intensity
            }) 

    df_nuclei = pd.DataFrame(df_nuclei)
    df_membrane = pd.DataFrame(df_membrane)
    df_background = pd.DataFrame(df_background)

    df_flat_nuclei = flatten_df(df_nuclei, 'nuclei')
    df_flat_membrane = flatten_df(df_membrane, 'membrane')
    df_flat_non_cellular = flatten_df(df_background, 'non_cellular')
    
    df_results = pd.concat([df_flat_nuclei, df_flat_membrane, df_flat_non_cellular])
    df_results['samples'] = sample
    df_results['tissue_area'] = tissue_area
    #df_results['tissue_intensity'] = tissue_mean_intensity

    df_nuclei['samples'] = sample
    df_membrane['samples'] = sample
    df_background['samples'] = sample
    return df_results, df_nuclei, df_membrane, df_background, nuclei_image_dict

