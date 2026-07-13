import cv2
import numpy as np

# 读取图片，替换为你的图片绝对路径
img = cv2.imread("2.png")

    # 创建画布，用来同时画两种轮廓
img_show = img.copy()
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.imshow("hui", gray)

    # 反向二值化（适配白底黑色图标，解决全黑问题）
ret, binary = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)
cv2.imshow("er", binary)
    # 只提取最外层外部轮廓
contours = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]

    # 1. 红色绘制【原始完整外部轮廓】，线条粗2
cv2.drawContours(img_show, contours, -1, (0, 0, 255), thickness=2)

    # 2. 绿色叠加绘制【多边形近似轮廓】，线条粗2，覆盖在红色轮廓之上
for cnt in contours:
    epsilon = 0.005 * cv2.arcLength(cnt, closed=True)
    approx_cnt = cv2.approxPolyDP(cnt, epsilon, closed=True)
    cv2.drawContours(img_show, [approx_cnt], -1, (0, 255, 0), thickness=2)

    # 单窗口展示两种轮廓
cv2.imshow("1", img_show)
cv2.waitKey(0)
cv2.destroyAllWindows()