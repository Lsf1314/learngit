import numpy as np
import argparse
import cv2
import myutils
# 命令行参数
ap = argparse.ArgumentParser()

ap.add_argument('-i', '--image', type=str, default="card1.png", help="银行卡图片路径")
ap.add_argument('-t', "--template", type=str, default="kahao.png", help="0-9数字模板图路径")

args = vars(ap.parse_args())

# 卡种判断字典
FIRST_NUMBER = {"3": "American Express", "4": "Visa", "5": "MasterCard", "6": "Discover Card"}


def cv_show(name, img):
    cv2.imshow(name, img)
    cv2.waitKey(0)

#---------------------- 步骤1：加载数字模板，生成模板字典 digits={0:模板0,1:模板1...} ----------------------
ref_img = cv2.imread(args["template"])
ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
# 反向二值：黑底白数字
ref_bin = cv2.threshold(ref_gray, 10, 255, cv2.THRESH_BINARY_INV)[1]
# 获取模板所有外轮廓
ref_cnts = cv2.findContours(ref_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]

# 自定义：轮廓按x坐标从小到大排序（替代myutils工具）
def sort_contours_left2right(cnts):
    bounding_boxes = [cv2.boundingRect(c) for c in cnts]
    # 按矩形左上角x升序排序
    sorted_items = sorted(zip(cnts, bounding_boxes), key=lambda x: x[1][0])
    sorted_cnts = [item[0] for item in sorted_items]
    sorted_boxes = [item[1] for item in sorted_items]
    return sorted_cnts, sorted_boxes

ref_cnts, _ = sort_contours_left2right(ref_cnts)
digits_template = {}
# 遍历模板轮廓，裁剪并统一缩放尺寸
for num, cnt in enumerate(ref_cnts):
    x, y, w, h = cv2.boundingRect(cnt)
    roi = ref_bin[y:y+h, x:x+w]
    roi = cv2.resize(roi, (57, 88))
    digits_template[num] = roi

# ---------------------- 步骤2：读取银行卡，截取卡号区域ROI ----------------------
card = cv2.imread(args["image"])
h, w = card.shape[:2]


# 裁剪：根据你这张卡卡号位置，截取中间数字区域（按需微调y坐标范围）
# 坐标：y方向380~620，x全宽，只保留卡号行
card_roi = card[190:230, :]
cv_show("1", card_roi)

# 卡号区域预处理
roi_gray = cv2.cvtColor(card_roi, cv2.COLOR_BGR2GRAY)
# 高斯模糊降噪
blur = cv2.GaussianBlur(roi_gray, (5, 5), 0)
# 反向二值，白色数字黑色背景
roi_bin = cv2.threshold(blur, 150, 255, cv2.THRESH_BINARY_INV)[1]
cv_show("er", roi_bin)

# ---------------------- 步骤3：提取卡号数字轮廓，按x从小到大排序 ----------------------

# 计算轮廓：cv2.findContours()函数接受的参数为二值图，即黑白的（不是灰度图），
# cv2.RETR_EXTERNAL 只检测外轮廓，cv2.CHAIN_APPROX_SIMPLE只保留终点坐标
refCnts = cv2.findContours(card_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
cv2.drawContours(card_roi, refCnts, -1, color=(0, 0, 255), thickness=3)
cv_show('refCnts', card_roi)
refCnts = myutils.sort_contours(refCnts, method="left-to-right")[0] # 排序，从左到右，从上到下
digits = {} # 保存模板中每个数字对应的像素值

for (i, c) in enumerate(refCnts): # 遍历每一个轮廓
    (x, y, w, h) = cv2.boundingRect(c) # 计算外接矩形并且resize成合适大小
    roi = card_roi[y:y + h, x:x + w]
    roi = cv2.resize(roi, dsize=(57, 88)) # 缩放至指定大小
    cv_show('ro',roi)
    digits[i] = roi # 每一个数字对应每一个模板

print(digits)

# ---------------------- 步骤4：模板匹配识别每个数字，输出字典 ----------------------
card_result_dict = {}
# 遍历排序后的数字轮廓
for idx, cnt in enumerate(digits):
    x, y, w_c, h_c = cv2.boundingRect(cnt)
    # 裁剪单个数字
    num_roi = roi_bin[y:y+h_c, x:x+w_c]
    num_roi = cv2.resize(num_roi, (57, 88))
    max_match_score = -1
    predict_num = -1

    # 和0-9模板逐个匹配
    for num, template in digits_template.items():
        match_res = cv2.matchTemplate(num_roi, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, _ = cv2.minMaxLoc(match_res)
        if score > max_match_score:
            max_match_score = score
            predict_num = num
    # 存入字典：轮廓顺序（x从小到大）: 识别到的数字
    card_result_dict[idx] = predict_num

# 输出最终卡号字典（已按x从小到大排序）
print("卡号识别字典（key=从左到右序号，value=数字）：")
print(card_result_dict)
# 拼接完整卡号
card_num = "".join([str(v) for v in card_result_dict.values()])
print("完整识别卡号：", card_num)
print("卡片类型：", FIRST_NUMBER.get(card_num[0], "未知卡种"))



def tiqu(image, zidian):
    
    cv2.imshow(image)
    cv2.waitKey(0)
    image=cv2.bitwise_not(image)
    refCnts = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    cv2.drawContours(image, refCnts, -1, color=(0, 0, 255), thickness=3)

    refCnts = myutils.sort_contours(refCnts, method="left-to-right")[0] # 排序，从左到右，从上到下

    for (i, c) in enumerate(refCnts): # 遍历每一个轮廓
        (x, y, w, h) = cv2.boundingRect(c) # 计算外接矩形并且resize成合适大小
        roi = image[y:y + h, x:x + w]
        roi = cv2.resize(roi, dsize=(57, 88)) # 缩放至指定大小
        cv_show('ro',roi)
        zidian[i] = roi # 每一个数字对应每一个模板
    return zidian