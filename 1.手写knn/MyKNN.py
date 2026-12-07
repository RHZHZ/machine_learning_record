import numpy as np
from collections import Counter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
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
        return self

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
# 归一化处理
def normalize(X_train,X_test):
    mean = X_train.mean(axis=0,keepdims=True) #(1,n)
    std = X_train.std(axis=0,keepdims=True) #(1,n)
    return (X_train - mean) / std,(X_test - mean) / std

def accuracy(y_true,y_pred):
    return np.mean(y_true == y_pred)

if __name__ == "__main__":
   iris = load_iris()
   X,y = iris.data,iris.target
   X_train, X_test, y_train, y_test = train_test_split(
       X, y, test_size=0.2, random_state=42, stratify=y)
   X_train_n, X_test_n = normalize(X_train, X_test)
for k in [1, 3, 5, 7, 9]:
    knn = MyKnn(k=k).fit(X_train_n, y_train)
    print(f"K={k}  准确率: {accuracy(y_test, knn.predict(X_test_n)):.3f}")