import cv2
import numpy as np

# 打开本地摄像头
cap = cv2.VideoCapture(0)

# 循环读取每一帧画面
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("无法读取摄像头画面")
        break

    # 1. 转换灰度图
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 2. Canny边缘检测
    canny = cv2.Canny(gray, 60, 180)

    # 3. Sobel X方向梯度（浮点存储+绝对值）
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, dx=1, dy=0, ksize=3)
    sobel_x_abs = cv2.convertScaleAbs(sobel_x)

    # 4. Sobel反向二值化（大于阈值变黑，小于阈值变白）
    # 阈值100可自行调整
    _, sobel_inv_binary = cv2.threshold(sobel_x_abs, 100, 255, cv2.THRESH_BINARY_INV)

    # 窗口展示所有结果
    cv2.imshow("Canny", canny)
    cv2.imshow("Sobel", sobel_x_abs)
    cv2.imshow("Sobel_new", sobel_inv_binary)

    # 按下 q 键退出循环
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()