import cv2
import numpy as np


def iou(boxA, boxB):
    # boxes: [x1,y1,x2,y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    inter = interW * interH
    areaA = (boxA[2]-boxA[0])*(boxA[3]-boxA[1])
    areaB = (boxB[2]-boxB[0])*(boxB[3]-boxB[1])
    if (areaA + areaB - inter) == 0:
        return 0.0
    return inter / float(areaA + areaB - inter)


def random_windows(img_shape, N=1000, min_size=16):
    h,w = img_shape
    boxes = []
    for i in range(N):
        ww = np.random.randint(min_size, w//2)
        hh = np.random.randint(min_size, h//2)
        x1 = np.random.randint(0, w - ww)
        y1 = np.random.randint(0, h - hh)
        boxes.append([x1,y1,x1+ww,y1+hh])
    return boxes
