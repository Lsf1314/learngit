import cv2

'''------------模板匹配------------'''
# cv2.matchTemplate(image, templ, method, result=None, mask=None)
# image：待搜索图像
# templ：模板图像
# method：计算匹配程度的方法,可以有：
# TM_SQDIFF 平方差匹配法：该方法采用平方差来进行匹配；匹配越好，值越小；匹配越差，值越大。
# TM_CCORR 相关匹配法：该方法采用乘法操作；数值越大表明匹配程度越好。
# TM_CCOEFF 相关系数匹配法：数值越大表明匹配程度越好。
# TM_SQDIFF_NORMED 归一化平方差匹配法，匹配越好，值越小；匹配越差，值越大。
# TM_CCORR_NORMED 归一化相关匹配法，数值越大表明匹配程度越好。
# -> TM_CCOEFF_NORMED 归一化相关系数匹配法，数值越大表明匹配程度越好。

kele = cv2.imread('kele.png')
template = cv2.imread('template.png')
cv2.imshow('kele', kele)
cv2.imshow('template', template)
cv2.waitKey(0)

# 获取模板高、宽
h, w = template.shape[:2]
# 执行模板匹配，返回匹配结果矩阵
res = cv2.matchTemplate(kele, template, cv2.TM_CCOEFF_NORMED)

# cv2.minMaxLoc 获取矩阵最小值、最大值，以及对应坐标
min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
# 最佳匹配左上角坐标
top_left = max_loc
# 计算匹配区域右下角坐标
bottom_right = (top_left[0] + w, top_left[1] + h)
# 在原图绘制匹配矩形
kele_template = cv2.rectangle(kele, top_left, bottom_right, color=(0, 255, 0), thickness=2)

cv2.imshow('kele_template', kele_template)
cv2.waitKey(0)
cv2.destroyAllWindows