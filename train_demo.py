import cv2
from train import learn_cc_parameters

# Very small demo using one sample image with one fake GT box (manual)
img = cv2.imread('sample.jpg')
if img is None:
    img = cv2.imread('../New folder/canny-edge-detector-KhadijaMasud/sample_images/1.png')
if img is None:
    print('No sample image found for training demo')
else:
    # fake GT: central box
    h,w = img.shape[:2]
    gt = [[w//4, h//4, 3*w//4, 3*h//4]]
    imgs = [(img, gt)]
    best_exp = learn_cc_parameters(imgs, bins=(4,4,4), expand_vals=[1.2,1.4,1.6])
    print('Best expand:', best_exp)
