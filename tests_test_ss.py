import cv2
import numpy as np
from superpixel_straddling import compute_superpixels, build_superpixel_integrals, straddling_score_for_window

img = cv2.imread('sample.jpg')
if img is None:
    img = cv2.imread('../New folder/canny-edge-detector-KhadijaMasud/sample_images/1.png')
if img is None:
    print('No sample image found for SS test')
else:
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    labels = compute_superpixels(lab)
    sp = build_superpixel_integrals(labels)
    h,w = img.shape[:2]
    boxes = []
    for i in range(10):
        x1 = np.random.randint(0, w-40)
        y1 = np.random.randint(0, h-40)
        x2 = x1 + np.random.randint(30, min(200,w-x1))
        y2 = y1 + np.random.randint(30, min(200,h-y1))
        sc = straddling_score_for_window(labels, sp, x1,y1,x2,y2)
        boxes.append(((x1,y1,x2,y2), sc))
    out = img.copy()
    for (x1,y1,x2,y2), sc in boxes:
        cv2.rectangle(out, (x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(out, f'{sc:.2f}', (x1,y1+12), cv2.FONT_HERSHEY_SIMPLEX, 0.5,(0,255,0),1)
    cv2.imwrite('ss_demo.jpg', out)
    print('Saved ss_demo.jpg')
