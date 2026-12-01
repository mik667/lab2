import sys

import numpy as np
import cv2 as cv

path = sys.argv[1] if len(sys.argv) > 1 else "kremlin.jpg"
img = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)
if img is None:
    sys.exit(f"Не удалось открыть {path}")

gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
sift = cv.SIFT_create()
kp = sift.detect(gray, None)
img = cv.drawKeypoints(gray, kp, img, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv.imwrite("sift_keypoints.jpg", img)
print(f"Найдено ключевых точек: {len(kp)}. Результат: sift_keypoints.jpg")
