import numpy as np
import cv2
import myutils

# 绘图展示封装
def cv_show(name, img):
    cv2.imshow(name, img)
    cv2.waitKey(0)

def img_adaptive_binary(img, blockSize=11, C=2, inverse=False):
    """
    图像预处理：灰度 + 自适应二值 + 可选颜色反转
    :param img: cv2.imread读取的原始BGR图像
    :param blockSize: 自适应阈值块大小，必须奇数
    :param C: 阈值修正值
    :param inverse: 是否取反（True黑底白字，False白底黑字）
    :return: gray灰度图, binary二值图
    """
    # 1. 转灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 2. 自适应二值化
    binary = cv2.adaptiveThreshold(
        gray,
        maxValue=255,
        adaptiveMethod=cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresholdType=cv2.THRESH_BINARY,
        blockSize=blockSize,
        C=C
    )
    
    # 3. 颜色反转（黑白互换）
    if inverse:
        binary = cv2.bitwise_not(binary)
    return gray, binary

# 提取数字模板函数
def extract_digit_template(image):
    # 修复imshow缺少窗口名
    cv2.imshow("binary_img", image)
    cv2.waitKey(0)

    
    image = cv2.threshold(image, 10, 255, cv2.THRESH_BINARY_INV)[1]
    cv_show('binary', ref)
    # 【删除】bitwise_not，前面已经二值反转，无需再次取反
    # 查找外部轮廓

    refCnts = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    refCnts = refCnts[0] if len(refCnts) == 2 else refCnts[1]

    # 绘制轮廓查看
    draw_img = image.copy()
    cv2.drawContours(draw_img, refCnts, -1, color=(0, 0, 255), thickness=3)
    cv_show("contours", draw_img)

    # 轮廓从左到右排序
    refCnts = myutils.sort_contours(refCnts, method="left-to-right")[0]

    digit_dict = {}
    for (i, c) in enumerate(refCnts):
        x, y, w, h = cv2.boundingRect(c)
        roi = image[y:y + h, x:x + w]
        roi = cv2.resize(roi, dsize=(57, 88))
        cv_show(f'roi_{i}', roi)
        digit_dict[i] = roi
    return digit_dict

# 主流程
if __name__ == "__main__":
    img = cv2.imread("kahao.png")
    # 图片读取判空
    if img is None:
        raise FileNotFoundError("无法读取 kahao.png，请检查文件路径！")
    cv_show('img', img)
    image = img.copy()
    # 转灰度
    ref = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cv_show('gray', ref)

    # 二值化：黑底白字
    ref = cv2.threshold(ref, 10, 255, cv2.THRESH_BINARY_INV)[1]
    cv_show('binary', ref)

    p,q= img_adaptive_binary(image, blockSize=11, C=2, inverse=True)

    cv_show('1', p)
    cv_show('2', q)
    # 提取模板字典
    #zidian = extract_digit_template(ref)


    # card = cv2.imread("card1.png")

    # h, w = card.shape[:2]

    # # 裁剪：根据你这张卡卡号位置，截取中间数字区域（按需微调y坐标范围）
    # # 坐标：y方向380~620，x全宽，只保留卡号行
    # card_roi = card[190:230, :]
    # cv_show("1", card_roi)

    # # 卡号区域预处理
    # roi_gray = cv2.cvtColor(card_roi, cv2.COLOR_BGR2GRAY)

    
    # roi_bin = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY| cv2.THRESH_OTSU)[1] 

    # cv_show("er", roi_bin)

    
    # zidian1=extract_digit_template(roi_bin)
    

    # 释放所有窗口
    cv2.destroyAllWindows()