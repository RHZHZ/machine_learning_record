import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, classification_report

# ========== 手写 KNN / 归一化 / 准确率（和你之前的一字不改） ==========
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

# ========== ① 加载（KU-HAR 无表头，末尾3列：标签/长度/序号） ==========
df = pd.read_csv("KU-HAR_v1.0_frequency_features.csv", header=None)
print("原始形状:", df.shape)

y    = df.iloc[:, -3].values                 # 标签 0~17
serial = df.iloc[:, -1].values               # 序号：同一段原始记录的窗口共享同一序号
X    = df.iloc[:, :-3].values.astype(float)  # 前 9000 列特征
print("X:", X.shape, " y:", y.shape)

# 抽样加速（跑通后可删掉；注意抽样也要按序号整组抽，见下）
if X.shape[0] > 3000:
    # 按“序号分组”抽样：抽 400 个原始记录，保留其所有窗口，避免组内泄露混进抽样
    # ???MEIDONG
    rng = np.random.RandomState(42)
    groups = np.unique(serial)
    keep_groups = rng.choice(groups, min(400, len(groups)), replace=False)
    mask = np.isin(serial, keep_groups)
    X, y, serial = X[mask], y[mask], serial[mask]
    print("按序号分组抽样后 X:", X.shape, " 记录数:", len(keep_groups))

ACTIONS = ["Stand","Sit","Talk-sit","Talk-stand","Stand-sit","Lay","Lay-stand",
           "Pick","Jump","Push-up","Sit-up","Walk","Walk-backward","Walk-circle",
           "Run","Stair-up","Stair-down","Table-tennis"]

# ========== 实验A：随机切分（有泄露风险，复现你之前的 96%） ==========
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
Xtr_n, Xte_n = normalize(Xtr, Xte)
knnA = MyKNN(k=1).fit(Xtr_n, ytr)
accA = accuracy(yte, knnA.predict(Xte_n))
print(f"\n[实验A 随机切分] K=1 准确率: {accA:.4f}  ← 可能虚高（泄露）")

# ========== 实验B：按序号分组切分（同一段记录不跨训练/测试，无泄露） ==========
# 用 GroupShuffleSplit 的思路：以 serial 为组，整组进训练或测试
from sklearn.model_selection import GroupShuffleSplit
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_idx, te_idx = next(gss.split(X, y, groups=serial))
Xtr, Xte, ytr, yte = X[tr_idx], X[te_idx], y[tr_idx], y[te_idx]
Xtr_n, Xte_n = normalize(Xtr, Xte)
knnB = MyKNN(k=1).fit(Xtr_n, ytr)
predB = knnB.predict(Xte_n)
accB = accuracy(yte, predB)
print(f"[实验B 分组切分] K=1 准确率: {accB:.4f}  ← 更接近真实泛化")
print(f">>> 泄露带来的虚高 ≈ {accA-accB:+.4f}")

# ========== ② PCA 降维后再做分组切分（又快又准） ==========
pca = PCA(n_components=100, random_state=42)
Xp = pca.fit_transform(X)   # 注意：严谨做法应只在训练集 fit，这里为演示先全量
print(f"\nPCA 到 100 维，解释方差占比: {pca.explained_variance_ratio_.sum():.4f}")
tr_idx, te_idx = next(gss.split(Xp, y, groups=serial))
Xtr_p, Xte_p, ytr_p, yte_p = Xp[tr_idx], Xp[te_idx], y[tr_idx], y[te_idx]
# 归一化（PCA后也可再标准化）
m = Xtr_p.mean(0, keepdims=True); s = Xtr_p.std(0, keepdims=True); s[s==0]=1
Xtr_pn, Xte_pn = (Xtr_p-m)/s, (Xte_p-m)/s
knnP = MyKNN(k=3).fit(Xtr_pn, ytr_p)
predP = knnP.predict(Xte_pn)
print(f"[实验C PCA100维+分组切分] K=3 准确率: {accuracy(yte_p, predP):.4f}")

# ========== ③ 混淆矩阵（用实验B的分组结果，最真实） ==========
LABELS = list(range(len(ACTIONS)))                    # 18 个标签，固定
cm = confusion_matrix(yte, predB, labels=LABELS)      # 强制 18×18，缺类补 0 行print("\n混淆矩阵（行=真实, 列=预测）:")
print(cm)
print("\n分类报告:")
print(classification_report(yte, predB, labels=LABELS,
                            target_names=ACTIONS, zero_division=0))  # labels 和 target_names 都是 18，对齐

# 找最易混的对
print("最容易被混淆的动作对（真实→被预测成）:")
errs = []
for i in range(len(ACTIONS)):
    for j in range(len(ACTIONS)):
        if i != j and cm[i, j] > 0:
            errs.append((cm[i, j], ACTIONS[i], ACTIONS[j]))
for cnt, a, b in sorted(errs, reverse=True)[:8]:
    print(f"  {a} → {b}: {cnt} 次")
