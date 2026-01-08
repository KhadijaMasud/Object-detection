import cv2
import numpy as np
from ms_saliency import multi_scale_saliency

img = cv2.imread('sample.jpg')
if img is None:
   
    img = cv2.imread('../New folder/canny-edge-detector-KhadijaMasud/sample_images/1.png')
if img is None:
    print('No sample image found for MS test')
else:
    sal_maps, binmaps = multi_scale_saliency(img)
    for i, sm in enumerate(sal_maps):
        norm = (sm - sm.min())/(sm.max()-sm.min()+1e-8)
        cv2.imwrite(f'sal_scale_{i}.png', (norm*255).astype('uint8'))
    for i, bm in enumerate(binmaps):
        cv2.imwrite(f'bin_scale_{i}.png', (bm*255).astype('uint8'))
    print('Saved saliency and binary maps')
