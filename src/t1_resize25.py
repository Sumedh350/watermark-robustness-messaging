import cv2, numpy as np
from imwatermark import WatermarkDecoder
from common import *
for n in ["img_0000.png", "img_0024.png", "img_0100.png"]:
    img = cv2.imread(f"data/watermarked/dwtDctSvd/{n}")
    small = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)  # same call pattern as attacks.resize_ud with n=round(512*25/100)
    assert small.shape[:2] == (128, 128)
    up = cv2.resize(small, (512, 512), interpolation=cv2.INTER_LINEAR); assert up.shape[:2] == (512, 512)
    bits = WatermarkDecoder("bits", NBITS).decode(up, "dwtDctSvd")
    print(n, small.shape, up.shape, np.mean(np.array(bits) == np.array(PAYLOAD)))
import sys; sys.path.insert(0, "src")
from attacks import resize_ud
a = resize_ud(img, 25); print("attacks.resize_ud(25) equal to manual:", np.array_equal(a, up))
