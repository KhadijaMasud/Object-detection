import cv2
import numpy as np
from color_contrast import rgb2lab, quantize_lab, build_integral_histograms, color_contrast_score

img = cv2.imread('sample.jpg')
if img is None:
    img = cv2.imread('../New folder/canny-edge-detector-KhadijaMasud/sample_images/1.png')
if img is None:
    print('No sample image found for CC test')
else:
    lab = rgb2lab(img)
    binmap, num_bins = quantize_lab(lab)
    iis = build_integral_histograms(binmap, num_bins)
    h,w = img.shape[:2]
    heat = np.zeros((h,w), dtype=np.float32)
    # sample windows and add score to heatmap center
    for i in range(500):
        x1 = np.random.randint(0, w-40)
        y1 = np.random.randint(0, h-40)
        x2 = x1 + np.random.randint(20, min(200,w-x1))
        y2 = y1 + np.random.randint(20, min(200,h-y1))
        sc = color_contrast_score(iis, x1,y1,x2,y2, surround_expand=1.4, img_shape=(h,w))
        cx = (x1+x2)//2
        cy = (y1+y2)//2
        heat[cy, cx] = max(heat[cy, cx], sc)
    # normalize and save heatmap
    nm = (heat - heat.min())/(heat.max()-heat.min()+1e-8)
    cmap = cv2.applyColorMap((nm*255).astype('uint8'), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(img, 0.6, cmap, 0.4, 0)
    cv2.imwrite('cc_heat.jpg', overlay)
    print('Saved cc_heat.jpg')
