import cv2

# # 读取原图
# phone = cv2.imread('phone.png')
# # 灰度图处理
# phone_gray = cv2.cvtColor(phone,cv2.COLOR_BGR2GRAY)
# cv2.imshow('phone_b',phone_gray)
# cv2.waitKey(0)

# # 阈值处理转为二值图
# ret, phone_binary = cv2.threshold(phone_gray, 120, 255, cv2.THRESH_BINARY)
# cv2.imshow('phone_binary',phone_binary)
# cv2.waitKey(0)

# # 查找轮廓，返回轮廓与层级结构
# contours, hierarchy = cv2.findContours(phone_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
# # 通用写法：完整保存所有轮廓点
# # contours = cv2.findContours(phone_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[-2]
# print(hierarchy)
# print(len(contours))

# # 复制原图用于绘制轮廓
# image_copy = phone.copy()
# # contourIdx=-1 绘制全部轮廓，绿色，线条粗细2
# # cv2.drawContours(image=image_copy, contours=contours, contourIdx=-1, color=(0,255,0),thickness=2)
# # cv2.imshow('Contours_show', image_copy)
# # cv2.waitKey(0)

# #循环逐个绘制轮廓示例（注释）
# for i in range(len(contours)):
#     image_copy = cv2.drawContours(image=image_copy, contours=contours, contourIdx=i,color=(0,255,0),thickness=3)
#     cv2.imshow('Contours_show', image_copy)
#     cv2.waitKey(0)

# cv2.destroyAllWindows()


# '''轮廓特征'''
# # cv2.contourArea(contour[, oriented]) → retval      轮廓面积
# # contour: 顶点构成的二维向量组（如轮廓列表contours中的一个轮廓）
# # oriented: 定向区域标志，默认值为False，返回面积的绝对值，True 时则根据轮廓方向返回带符号的数值

# phone = cv2.imread('phone.png')#读取原图
# phone_gray = cv2.cvtColor(phone,cv2.COLOR_BGR2GRAY)#灰度图的处理
# ret, phone_binary = cv2.threshold(phone_gray, 120, 255, cv2.THRESH_BINARY)#阈值处理为二值
# contours = cv2.findContours(phone_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[-2]

# area_0 = cv2.contourArea(contours[0])    #轮廓面积
# print(area_0)
# area_1 = cv2.contourArea(contours[1])
# print(area_1)

# # arcLength(InputArray curve, bool closed)          轮廓周长
# # curve，输入的二维点集（轮廓顶点），可以是 vector 或 Mat 类型。
# # closed，用于指示曲线是否封闭。
# length = cv2.arcLength(contours[0],closed=True)
# print(length)

# # 根据面积显示特定轮廓
# a_list=[]
# for i in contours:
#     if cv2.contourArea(i)>10000:
#         a_list.append(i)

# image_copy = phone.copy()
# image_copy = cv2.drawContours(image=image_copy, contours=a_list, contourIdx=-1,color=(0,255,0),thickness=3)
# cv2.imshow('Contours_show_10000', image_copy)
# cv2.waitKey(0)

# '''轮廓定位好方法  根据轮廓面积进行排序'''
# sortcnt = sorted(contours, key=cv2.contourArea, reverse=True)[0]  # 选取最大面积的轮廓
# image_contours = cv2.drawContours(image_copy, contours= [sortcnt],contourIdx=-1,color=(0,0,255),thickness=3)#绘制轮廓
# cv2.imshow('image_contours', image_contours)
# cv2.waitKey(0)

# cv2.destroyAllWindows()


'''轮廓特征'''
# cv2.contourArea(contour[, oriented]) → retval    轮廓面积
# contour: 顶点构成的二维向量组（如轮廓列表contours中的一个轮廓）
# oriented: 定向区域标志，默认值为False，返回面积的绝对值，True 时则根据轮廓方向返回带符号的数值

# ========== 1. 轮廓最小外接圆 ==========
phone = cv2.imread('phone.png')#读取原图
phone_gray = cv2.cvtColor(phone,cv2.COLOR_BGR2GRAY)#灰度图的处理
ret, phone_binary = cv2.threshold(phone_gray, 120, 255, cv2.THRESH_BINARY)#阈值处理为二值
contours = cv2.findContours(phone_binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)[-2]

cnt = contours[0]
(x,y),r = cv2.minEnclosingCircle(cnt)#计算轮廓的外接圆
phone_circle = cv2.circle(phone, (int(x),int(y)), int(r), (0,255,0), thickness=2)#绘制外接圆的方法
cv2.imshow('phone_circle',phone_circle)
cv2.waitKey(0)

# ========== 2. 轮廓最小外接矩形 ==========
x,y,w,h = cv2.boundingRect(cnt)#计算轮廓的最小外接矩形
phone_rectangle = cv2.rectangle(phone, pt1=(x,y), pt2=(x+w,y+h), color=(0,255,0), thickness=2) #在图像上绘制矩形
cv2.imshow('phone_rectangle',phone_rectangle)
cv2.waitKey(0)

# ========== 3. 轮廓多边形近似 approxPolyDP ==========
# # approx = cv2.approxPolyDP(curve, epsilon, closed)
# # 参数说明:
# # curve: 输入轮廓。
# # epsilon: 近似精度，即两个轮廓之间最大的欧式距离。该参数越小，得到的近似结果越接近实际轮廓；反之，得到的近似结果会更加粗略。
# # closed: 布尔类型的参数，表示是否封闭轮廓。如果是 True，表示输入轮廓是封闭的，近似结果也会是封闭的；否则表示输入轮廓不是封闭的，近似结果也不会是封闭的。
# # 返回值: approx：近似结果，是一个ndarray数组，为1个近似后的轮廓，包含了近似出来的轮廓上的点的坐标

phone = cv2.imread('phone.png')
phone_gray = cv2.cvtColor(phone,cv2.COLOR_BGR2GRAY) #转换为灰度图
ret,phone_thresh = cv2.threshold(phone_gray, 120, 255, cv2.THRESH_BINARY)  #二值化
# image, contours, hierarchy = cv2.findContours(phone_thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)#获取轮廓
contours = cv2.findContours(phone_thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)[-2]

epsilon = 0.01 * cv2.arcLength(contours[0], closed=True)      #设置近似精度 【h越<ε，ε越小，点越多，越精确】
approx = cv2.approxPolyDP(contours[0], epsilon, closed=True)  #对轮廓进行近似

print(contours[0].shape)
print(approx.shape)

phone_new = phone.copy()
image_contours = cv2.drawContours(phone_new, contours=[approx],contourIdx=-1,color=(0,255,0),thickness=3)#绘制轮廓
cv2.imshow('phone',phone)
cv2.waitKey(0)
cv2.imshow('image_contours',image_contours)
cv2.waitKey(0)

cv2.destroyAllWindows()