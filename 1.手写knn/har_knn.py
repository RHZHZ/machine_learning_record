import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from collections import Counter
# har_knn.py = 读数据（拆 X/y）→ 抽样提速 → 分层切分 → 归一化 → 循环试 K 看准确率。
# 它和 ku_har_enhanced.py 的区别是：这份是基础版（随机切分，可能泄露虚高），
# enhanced 版额外加了分组切分（验证泄露）+ PCA 降维 + 混淆矩阵。
# ---------- MyKNN / normalize / accuracy：和你之前的一字不改 ----------
class MyKNN:
    def __init__(self, k=3):
        self.k = k
    def fit(self, X, y):
        self.X_train = np.array(X); self.y_train = np.array(y); return self
    def predict(self, X):
        return np.array([self._predict(x) for x in np.array(X)])
    def _predict(self, x):
        d = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
        idx = np.argsort(d)[:self.k]
        return Counter(self.y_train[idx]).most_common(1)[0][0]

def normalize(X_train, X_test):
    mean = X_train.mean(axis=0, keepdims=True)
    std  = X_train.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std

def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

# ---------- ① 加载（关键修正） ----------
df = pd.read_csv("KU-HAR_v1.0_frequency_features.csv", header=None)  # 没有表头！
print("原始形状:", df.shape)

# 末尾3列: 倒数第3=标签(0~17), 倒数第2=长度, 倒数第1=序号
y = df.iloc[:, -3].values          # 标签
X = df.iloc[:, :-3].values.astype(float)   # 前面全是特征, 丢掉末尾3列
print("X 形状:", X.shape, " y 形状:", y.shape)
print("类别分布:\n", pd.Series(y).value_counts().sort_index())

# 数据量大, 先抽样跑通流程(跑通后删掉这行用全量)
if X.shape[0] > 3000:
    idx = np.random.RandomState(42).choice(X.shape[0], 3000, replace=False)
    X, y = X[idx], y[idx]
    print("抽样后 X 形状:", X.shape)

# ---------- ② 切分 ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---------- ③ 归一化 ----------
X_train_n, X_test_n = normalize(X_train, X_test)

# ---------- ④ 试 K ----------
for k in [1, 3, 5, 7]:
    knn = MyKNN(k=k).fit(X_train_n, y_train)
    print(f"K={k}  准确率: {accuracy(y_test, knn.predict(X_test_n)):.4f}")