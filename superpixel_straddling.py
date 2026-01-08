import numpy as np
from skimage import segmentation, color
import cv2
from integral_utils import integral_image, sum_rect

# Simple SS implementation using felzenszwalb

def compute_superpixels(img, method='felzenszwalb', scale=100, sigma=0.5, min_size=50):
    """Return labels (H,W) superpixel map."""
    if method == 'felzenszwalb':
        labels = segmentation.felzenszwalb(img, scale=scale, sigma=sigma, min_size=min_size)
    else:
        labels = segmentation.slic(img, n_segments=200, sigma=1, start_label=0)
    return labels


def build_superpixel_integrals(labels):
    """For each superpixel label, compute its integral image and total area.
    Returns dict: label -> (integral_image, area)
    """
    h,w = labels.shape
    out = {}
    unique = np.unique(labels)
    for lab in unique:
        mask = (labels == lab).astype(np.uint8)
        ii = integral_image(mask)
        area = int(mask.sum())
        out[int(lab)] = (ii, area)
    return out


def straddling_score_for_window(labels, sp_integrals, x1,y1,x2,y2):
    
    # find superpixels that intersect window by inspecting window region labels
    window_labels = np.unique(labels[y1:y2, x1:x2])
    penalty = 0.0
    for lab in window_labels:
        ii, area = sp_integrals[int(lab)]
        area_in = sum_rect(ii, x1, y1, x2, y2)
        area_out = area - area_in
        # avoid division by zero
        if area == 0:
            continue
        # per paper penalty (Eq 4): min(area_in, area_out)/area
        pen = min(area_in, area_out) / float(area)
        penalty += pen
    # normalize by number of superpixels considered
    if len(window_labels) > 0:
        penalty = penalty / len(window_labels)
    return penalty
