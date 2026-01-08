import numpy as np
import cv2
from ms_saliency import multi_scale_saliency
from color_contrast import rgb2lab, quantize_lab, build_integral_histograms, color_contrast_score
from utils import random_windows, iou

# Simple parameter learning routines

def learn_ms_thresholds(imgs, scales=[16,24,32,48,64]):
    """Brute force thresholds per scale by maximizing IoU on small set of images.
    imgs: list of (img, gt_boxes)
    returns dict scale->threshold
    """
    thresholds = {}
    for idx, s in enumerate(scales):
        best_t = 0.0
        best_score = -1
        for t in np.linspace(0.1, 1.0, 10):
            total_iou = 0
            for img, gts in imgs:
                _, bmaps = multi_scale_saliency(img, scales=[s], ms_thresh=None)
                bmap = bmaps[0]
                # binarize by t (note bmap is 0/1 already in our function if ms_thresh is set)
               
                # use mean+std times t
                sal_maps, _ = multi_scale_saliency(img, scales=[s], ms_thresh=None)
                sal = sal_maps[0]
                binmap = (sal >= (t * sal.max())).astype(np.uint8)
                # take connected components as boxes
                cnts, _ = cv2.findContours(binmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts:
                    x,y,w,h = cv2.boundingRect(c)
                    bb = [x,y,x+w,y+h]
                    best_gt_iou = 0
                    for g in gts:
                        best_gt_iou = max(best_gt_iou, iou(bb, g))
                    total_iou += best_gt_iou
            if total_iou > best_score:
                best_score = total_iou
                best_t = t
        thresholds[s] = best_t
    return thresholds


def learn_cc_parameters(imgs, bins=(4,4,4), expand_vals=[1.2,1.4,1.6,2.0]):
    """Grid search over surround expand values to separate object vs bg windows.
    imgs: list of (img, gt_boxes)
    returns best expand value
    """
    records = {}
    samples = []
    for img, gts in imgs:
        lab = rgb2lab(img)
        binmap, num_bins = quantize_lab(lab, bins=bins)
        iis = build_integral_histograms(binmap, num_bins)
        windows = random_windows(img.shape[:2], N=500)
        for w in windows:
            x1,y1,x2,y2 = w
            label = 0
            for g in gts:
                if iou(w, g) > 0.5:
                    label = 1
                    break
            samples.append((w, label, iis, img.shape[:2]))
    best_expand = expand_vals[0]
    best_score = -1
    for exp in expand_vals:
        correct = 0
        for w,label, iis, shp in samples:
            sc = color_contrast_score(iis, w[0],w[1],w[2],w[3], surround_expand=exp, img_shape=shp)
        # compute med
        scores_pos = [color_contrast_score(iis, w[0],w[1],w[2],w[3], surround_expand=exp, img_shape=shp)
                      for w,label,iis,shp in samples if label==1]
        scores_neg = [color_contrast_score(iis, w[0],w[1],w[2],w[3], surround_expand=exp, img_shape=shp)
                      for w,label,iis,shp in samples if label==0]
        if len(scores_pos)==0 or len(scores_neg)==0:
            continue
        # choose threshold that best separates
        all_scores = np.concatenate([scores_pos, scores_neg])
        thresh_candidates = np.linspace(all_scores.min(), all_scores.max(), 20)
        best_local = -1
        for th in thresh_candidates:
            tp = sum([1 for v in scores_pos if v>th])
            tn = sum([1 for v in scores_neg if v<=th])
            acc = (tp + tn)/float(len(all_scores))
            if acc > best_local:
                best_local = acc
        if best_local > best_score:
            best_score = best_local
            best_expand = exp
    return best_expand
