import numpy as np
import cv2
from integral_utils import integral_image, sum_rect


def rgb2lab(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)


def quantize_lab(img_lab, bins=(4,4,4)):
    """Quantize LAB into discrete bin IDs (0..num_bins-1)
    bins: tuple for L,A,B
    returns bin_ids HxW and num_bins
    """
    L_bins, A_bins, B_bins = bins
    L = img_lab[:,:,0]
    A = img_lab[:,:,1]
    B = img_lab[:,:,2]

    L_id = np.floor(L / (256.0 / L_bins)).astype(np.int32)
    A_id = np.floor(A / (256.0 / A_bins)).astype(np.int32)
    B_id = np.floor(B / (256.0 / B_bins)).astype(np.int32)

    L_id = np.clip(L_id, 0, L_bins-1)
    A_id = np.clip(A_id, 0, A_bins-1)
    B_id = np.clip(B_id, 0, B_bins-1)

    bin_id = L_id * (A_bins*B_bins) + A_id * B_bins + B_id
    num_bins = L_bins * A_bins * B_bins
    return bin_id, num_bins


def build_integral_histograms(bin_id_map, num_bins):
    """Build integral histograms: returns list of integral images per bin (or 3D array)
    Integral image for bin b: ii_b where sum_rect gives count of pixels of that bin.
    """
    h,w = bin_id_map.shape
   
    iis = np.zeros((num_bins, h+1, w+1), dtype=np.uint32)
    for b in range(num_bins):
        mask = (bin_id_map == b).astype(np.uint8)
        iis[b] = integral_image(mask)
    return iis


def hist_from_integral(iis, x1,y1,x2,y2):
    """Compute histogram vector for rect from integral histograms array iis.
    Returns float vector of counts (num_bins,)
    """
    num_bins = iis.shape[0]
    h = np.zeros(num_bins, dtype=np.float32)
    for b in range(num_bins):
        ii = iis[b]
        c = sum_rect(ii, x1, y1, x2, y2)
        h[b] = c
    return h


def chi_square_distance(h1, h2, eps=1e-8):
    """Chi-square distance between two histograms (normalized or raw)."""
    # ensure sum to 1
    s1 = h1.sum(); s2 = h2.sum()
    if s1 == 0 or s2 == 0:
        return 0.0
    h1n = h1 / (s1 + eps)
    h2n = h2 / (s2 + eps)
    num = (h1n - h2n)**2
    den = h1n + h2n + eps
    return 0.5 * np.sum(num / den)


def color_contrast_score(iis, x1,y1,x2,y2, surround_expand=1.2, img_shape=None):
   
    h_img, w_img = img_shape
    W = x2 - x1
    H = y2 - y1
    cx1 = max(0, int(x1 - (surround_expand-1.0)*W/2))
    cy1 = max(0, int(y1 - (surround_expand-1.0)*H/2))
    cx2 = min(w_img, int(x2 + (surround_expand-1.0)*W/2))
    cy2 = min(h_img, int(y2 + (surround_expand-1.0)*H/2))

    # compute histograms
    h_in = hist_from_integral(iis, x1,y1,x2,y2)
    h_surr = hist_from_integral(iis, cx1,cy1,cx2,cy2) - h_in
    # chi-square
    return chi_square_distance(h_in, h_surr)
