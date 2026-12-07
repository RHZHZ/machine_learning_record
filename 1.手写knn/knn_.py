import numpy as np
from collections import Counter
import matplotlib.pyplot as plt
class MyKnn:
    # 1. 初始化
    def __init__(self,k=3):
        self.k = k
        self.x_train = None
        self.y_train = None

    ## fit（存数据）→ 计算距离 → 排序取前 K → 投票 这个标准闭环。
    # 2. 训练过程(KNN是惰性学习，只是把数据记下来)
    def fit(self,X,y):
        self.x_train = np.array(X)
        self.y_train = np.array(y)

    # 3. 对外预测接口
    def predict(self,X):
        X = np.array(X)
        # 对每一个测试样本，调用_predict方法
        return np.array([self._predict(x) for x in X])

    # 4. 内部方法：预测单个样本
    def _predict(self,x):
        # 1. 计算欧氏距离(L2范数)
        # x 形状 (n,) , self.X_train 形状 (m, n) -> 广播机制逐行相减求平方和开根号
        distances = np.sqrt(np.sum((self.x_train - x) ** 2, axis=1))

        # 步骤2：按距离排序，取前K个的索引
        # argsort 返回的是从小到大排序的索引值
        k_indices = np.argsort(distances)[:self.k]

        # 步骤3：获取这 k 个邻居对应的标签
        k_labels = self.y_train[k_indices]

        # 步骤4：多数投票，most_common(1) 返回出现次数最多的元素
        most_common = Counter(k_labels).most_common(1)
        print(most_common[0])
        return most_common[0][0]


if __name__ == "__main__":
    # ================= 自造小数据 =================
    # 训练集：4个水果 [重量, 颜色深度]
    # 标签：0 表示不甜，1 表示甜
    X_train = [
        [150, 3],  # 不甜：轻、青
        [160, 4],  # 不甜：轻、偏青
        [200, 8],  # 甜：重、红
        [150, 3],  # 不甜：轻、青
        [160, 4],  # 不甜：轻、偏青
        [200, 4],  # 不甜：重、红
        [220, 3],  # 不甜：重、红
    ]
    y_train = [0, 0, 1, 1, 0, 0, 0]

    # 测试集：新来的水果 [180, 6] （中等重量，中等偏红）
    X_test = [[180, 6],[190,7]]

    # ================= 跑通测试 =================
    # 创建 KNN 实例，设 K=3
    knn = MyKnn(k=3)
    knn.fit(X_train, y_train)
    pred = knn.predict(X_test)
    print(pred)
    # 输出结果
    class_name = "甜" if pred[0] == 1 else "不甜"
    print(f"测试水果 [重量180g, 颜色6] 的预测结果是：{class_name} (标签: {pred[0]})")
    class_name = "甜" if pred[1] == 1 else "不甜"
    print(f"测试水果 [重量190g, 颜色7] 的预测结果是：{class_name} (标签: {pred[0]})")
    # 提取训练和测试数据
    X_arr = np.array(X_train)
    y_arr = np.array(y_train)
    test_point_1 = np.array(X_test[0])
    test_point_2 = np.array(X_test[1])

    plt.figure(figsize=(8, 5))
    # 画不甜的水果（红色）
    plt.scatter(X_arr[y_arr == 0][:, 0], X_arr[y_arr == 0][:, 1], c='red', label='不甜 (0)', s=100)
    # 画甜的水果（蓝色）
    plt.scatter(X_arr[y_arr == 1][:, 0], X_arr[y_arr == 1][:, 1], c='blue', label='甜 (1)', s=100)
    # 画测试水果1（绿色叉号）
    plt.scatter(test_point_1[0], test_point_1[1], c='green', marker='x', s=200, linewidths=3, label='测试水果')
    # 画测试水果2（hong叉号）
    plt.scatter(test_point_2[0], test_point_2[1], c='red', marker='x', s=200, linewidths=3, label='测试水果')

    plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows 常用黑体
    plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

    plt.xlabel('重量 (g)')
    plt.ylabel('颜色深度')
    plt.title('手写KNN - 水果甜度分类')
    plt.legend()
    plt.grid(True)
    plt.show()