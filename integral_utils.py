import numpy as np


def integral_image(img):
    """Return integral image with one-pixel padding (h+1, w+1) using int64 accumulators.
    Uses numpy.cumsum for stable integer accumulation.
    """
    if len(img.shape) == 3:
        raise ValueError('integral_image expects 2D array')
    arr = img.astype(np.int64)
    ii = arr.cumsum(axis=0).cumsum(axis=1)
    # pad top and left with zeros to mimic cv2.integral output
    ii_p = np.zeros((ii.shape[0]+1, ii.shape[1]+1), dtype=np.int64)
    ii_p[1:, 1:] = ii
    return ii_p


def sum_rect(ii, x1, y1, x2, y2):
    """Sum of rectangle [x1,x2) [y1,y2) using integral image ii (h+1, w+1).
    Coordinates are 0-based and half-open on x2,y2.
    """
    # ensure indices are ints
    x1 = int(x1); y1 = int(y1); x2 = int(x2); y2 = int(y2)
    return int(ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1])
