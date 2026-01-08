# Roll Number: Bscs23144
# Name: Khadija Masood
# Assignment 6

import argparse
import os
import glob
import csv
import cv2
import numpy as np
from ms_saliency import multi_scale_saliency
from superpixel_straddling import compute_superpixels, build_superpixel_integrals, straddling_score_for_window
from color_contrast import rgb2lab, quantize_lab, build_integral_histograms, color_contrast_score
from integral_utils import integral_image
from utils import random_windows
from skimage.segmentation import mark_boundaries


def _save_normalized_map(img, path):
    nm = (img - img.min()) / (img.max() - img.min() + 1e-8)
    cv2.imwrite(path, (nm * 255).astype('uint8'))


def process_image(image_path, out_folder, ext='jpg', n_windows=300, top_k=5, cc_expand=1.4):
    img = cv2.imread(image_path)
    if img is None:
        print('Failed to read image:', image_path)
        return
    h,w = img.shape[:2]
    print('Processing:', os.path.basename(image_path), '->', w, 'x', h)

    base = os.path.splitext(os.path.basename(image_path))[0]
    odir = os.path.join(out_folder, base)
    os.makedirs(odir, exist_ok=True)

    # MS
    sal_maps, binmaps = multi_scale_saliency(img)
    print('  MS: {} scales'.format(len(sal_maps)))
    for i, sm in enumerate(sal_maps):
        _save_normalized_map(sm, os.path.join(odir, f'{base}_sal_scale_{i}.{ext}'))
    for i, bm in enumerate(binmaps):
        cv2.imwrite(os.path.join(odir, f'{base}_bin_scale_{i}.{ext}'), (bm*255).astype('uint8'))
    combined = np.mean(sal_maps, axis=0)
    _save_normalized_map(combined, os.path.join(odir, f'{base}_ms_combined.{ext}'))

    # SS (superpixels)
    labels = compute_superpixels(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    sp_iis = build_superpixel_integrals(labels)
    print('  SS: {} superpixels'.format(len(sp_iis)))
    # overlay boundaries
    bound = mark_boundaries(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), labels)
    bound_img = (bound * 255).astype('uint8')[:, :, ::-1]  # RGB->BGR
    cv2.imwrite(os.path.join(odir, f'{base}_superpixels.{ext}'), bound_img)

    # CC (color contrast)
    lab = rgb2lab(img)
    binmap, num_bins = quantize_lab(lab)
    iis = build_integral_histograms(binmap, num_bins)
    print('  CC: {} bins'.format(num_bins))
    # build a simple heatmap by sampling windows and storing max score at center
    heat = np.zeros((h,w), dtype=np.float32)
    windows = random_windows(img.shape[:2], N=n_windows)
    results = []
    for wbox in windows:
        x1,y1,x2,y2 = wbox
        # ms density
        ms_score = 0.0
        for bmap in binmaps:
            ii = integral_image(bmap)
            area = (x2-x1)*(y2-y1)
            if area <= 0:
                continue
            count = int(ii[y2, x2] - ii[y1, x2] - ii[y2, x1] + ii[y1, x1])
            ms_score += count/float(area)
        ms_score = ms_score / len(binmaps)
        # ss score
        ss_score = straddling_score_for_window(labels, sp_iis, x1,y1,x2,y2)
        # cc score
        cc_score = color_contrast_score(iis, x1,y1,x2,y2, surround_expand=cc_expand, img_shape=img.shape[:2])
        score = 0.4*ms_score + 0.3*ss_score + 0.3*cc_score
        results.append((score, (x1,y1,x2,y2), ms_score, ss_score, cc_score))
        cx = int((x1+x2)/2)
        cy = int((y1+y2)/2)
        heat[cy, cx] = max(heat[cy, cx], score)

    # save CC heatmap overlay
    _save_normalized_map(heat, os.path.join(odir, f'{base}_cc_heat_raw.{ext}'))
    cmap = cv2.applyColorMap((255 * (heat - heat.min())/(heat.max()-heat.min()+1e-8)).astype('uint8'), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.6, cmap, 0.4, 0)
    cv2.imwrite(os.path.join(odir, f'{base}_cc_heat_overlay.{ext}'), overlay)

    # top proposals
    results.sort(key=lambda x: -x[0])
    top = results[:top_k]
    out = img.copy()
    csv_path = os.path.join(odir, f'{base}_proposals.csv')
    with open(csv_path, 'w', newline='') as cf:
        writer = csv.writer(cf)
        writer.writerow(['score','x1','y1','x2','y2','ms','ss','cc'])
        for i, (s, (x1,y1,x2,y2), ms_s, ss_s, cc_s) in enumerate(top):
            cv2.rectangle(out, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(out, f'{i+1}:{s:.2f}', (x1,y1+12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0),1)
            writer.writerow([f'{s:.6f}', x1,y1,x2,y2, f'{ms_s:.6f}', f'{ss_s:.6f}', f'{cc_s:.6f}'])
    cv2.imwrite(os.path.join(odir, f'{base}_proposals.{ext}'), out)

    print('  Saved results to', odir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Objectness (Group B) batch processing')
    parser.add_argument('--input_folder', required=True)
    parser.add_argument('--output_folder', required=True)
    parser.add_argument('--ext', default='jpg')
    parser.add_argument('--n_windows', type=int, default=300)
    parser.add_argument('--top_k', type=int, default=5)
    parser.add_argument('--cc_expand', type=float, default=1.4)
    args = parser.parse_args()

    inp = args.input_folder
    out = args.output_folder
    os.makedirs(out, exist_ok=True)

    # find image files 
    imgs = []
    for ext in ('*.jpg','*.jpeg','*.png','*.bmp'):
        imgs.extend(glob.glob(os.path.join(inp, ext)))
    imgs = sorted(imgs)
    if len(imgs) == 0:
        print('No images found in', inp)
    for fp in imgs:
        process_image(fp, out, ext=args.ext, n_windows=args.n_windows, top_k=args.top_k, cc_expand=args.cc_expand)
