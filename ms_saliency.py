import cv2
import numpy as np
from scipy.ndimage import uniform_filter

# Implementation of the Spectral Residual saliency per channel

def spectral_residual_saliency(img_gray):
    """Compute saliency map using spectral residual method.
    img_gray: float image in [0,255]
    returns saliency map normalized to [0,1]
    """
    f = np.fft.fft2(img_gray)
    log_ampl = np.log(np.abs(f) + 1e-8)
    phase = np.angle(f)

    # local average of log spectrum (3x3 box)
    avg = uniform_filter(log_ampl, size=3)
    spec_res = log_ampl - avg

    # reconstruct
    r = np.exp(spec_res + 1j * phase)
    sal = np.abs(np.fft.ifft2(r))**2

    # normalize
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    # smooth a bit to get blobs
    sal = cv2.GaussianBlur(sal.astype(np.float32), (5,5), 0)
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    return sal


def multi_scale_saliency(img, scales=[16,24,32,48,64], ms_thresh=None):
    """Compute multi-scale saliency maps and binary thresholding per scale.
    img: HxWx3 BGR image (uint8)
    returns: list of binary maps (per scale) and combined float score map
    """
    h,w = img.shape[:2]
    channels = cv2.split(img)

    sal_maps = []  # per scale average map
    binary_maps = []

    for s in scales:
        accum = np.zeros((h,w), dtype=np.float32)
        for ch in channels:
            small = cv2.resize(ch, (s,s), interpolation=cv2.INTER_AREA)
            sal_s = spectral_residual_saliency(small.astype(np.float32))
            sal_big = cv2.resize(sal_s, (w,h), interpolation=cv2.INTER_LINEAR)
            accum += sal_big
        accum /= 3.0
        sal_maps.append(accum)

        # thresholding
        if ms_thresh is None:
            t = np.mean(accum) + np.std(accum)
        else:
            t = ms_thresh
        binmap = (accum >= t).astype(np.uint8)
        binary_maps.append(binmap)
    # final score could be weighted sum of densities later using integral images
    return sal_maps, binary_maps
