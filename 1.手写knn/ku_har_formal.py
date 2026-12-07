"""
ku_har_formal_注释版.py —— 每一行都写清楚"这行在干嘛"
逻辑和 ku_har_formal.py 完全一样，只为阅读服务。
跑法：
  python ku_har_formal_注释版.py              # 全量（慢但可信）
  SAMPLE_N=3000 python ku_har_formal_注释版.py   # 抽3000条记录快速验证
"""

import os                                      # 用来读命令行里的 SAMPLE_N
import numpy as np                             # 数学运算：均值、标准差、距离
import pandas as pd                            # 读表格文件 CSV
from collections import Counter                # 数票：K个邻居里哪类最多
from sklearn.model_selection import train_test_split, GroupShuffleSplit  # 切分工具：普通 / 分组
from sklearn.decomposition import PCA         # 降维工具
from sklearn.metrics import confusion_matrix, classification_report      # 评估工具


# ==================== ① 三件老工具（一字没改） ====================

class MyKNN:                                   # 手写 KNN 分类器
    def __init__(self, k=3):                   # 构造方法：创建对象时设定 K
        self.k = k                             # 把 K 存成成员变量，后面投票用

    def fit(self, X, y):                       # 训练：KNN 是"惰性学习"
        self.X_train = np.array(X)             #   不学任何东西，只是把数据存下来
        self.y_train = np.array(y)             #   存标签
        return self                            #   返回自己，方便链式写 MyKNN().fit()

    def predict(self, X):                      # 预测：对一批样本逐个预测
        return np.array([self._predict(x) for x in np.array(X)])  # 列表推导式，每个 x 调一次 _predict

    def _predict(self, x):                     # 预测单个样本
        d = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))  # 欧氏距离：sqrt(Σ(训练样本-x)²)，axis=1按行算
        idx = np.argsort(d)[:self.k]           # 距离从小到大排序，取前 K 个的索引
        return Counter(self.y_train[idx]).most_common(1)[0][0]  # 这 K 个标签投票，返回最多的那类


def normalize(X_train, X_test):                # Z-score 归一化
    mean = X_train.mean(axis=0, keepdims=True) #   axis=0: 按列算每列均值；keepdims 保留成(1,特征数)方便广播
    std  = X_train.std(axis=0, keepdims=True)  #   同上，算每列标准差
    std[std == 0] = 1.0                        #   标准差为0的特征，除号换成1，防止除零报错
    return (X_train - mean) / std, (X_test - mean) / std  # 平移到0中心+缩放到1尺度；测试集用训练集的mean/std


def accuracy(y_true, y_pred):                  # 准确率
    return np.mean(y_true == y_pred)           # True当1、False当0，平均=猜对比例


ACTIONS = ["Stand", "Sit", "Talk-sit", "Talk-stand", "Stand-sit", "Lay", "Lay-stand",
           "Pick", "Jump", "Push-up", "Sit-up", "Walk", "Walk-backward", "Walk-circle",
           "Run", "Stair-up", "Stair-down", "Table-tennis"]  # 18个动作的名字，打印报告时用
LABELS = list(range(len(ACTIONS)))             # [0,1,...,17]，钉死18类，防"17对不上18"报错


# ==================== ② 加载数据 ====================

df = pd.read_csv("KU-HAR_v1.0_frequency_features.csv", header=None)  # 读CSV；header=None: 文件无表头行
print("原始形状:", df.shape)                   # 打印 (行数, 列数)，本例 (9185, 9003)
y      = df.iloc[:, -3].values                 # 倒数第3列 = 标签(0~17)，要预测的答案
serial = df.iloc[:, -1].values                 # 倒数第1列 = 序号(传感器记录的编号)，同段原始记录的窗口共用（分组防泄露靠它）
X      = df.iloc[:, :-3].values.astype(float)  # 除末尾3列外全是特征(9000个频域特征)，转float
print("X:", X.shape, " y:", y.shape)           # 确认拆出来的形状


# ==================== ③ 抽样（可选提速开关） ====================

SAMPLE_N = os.environ.get("SAMPLE_N")          # 命令行 SAMPLE_N=3000 传入；不传就是 None=全量
if SAMPLE_N is not None:                       # 如果传了
    SAMPLE_N = int(SAMPLE_N)                   #   转成整数
if SAMPLE_N is not None and X.shape[0] > SAMPLE_N:  # 传了 且 数据量比它大 → 抽样
    rng = np.random.RandomState(42)            #   固定种子的随机数，保证每次抽到同样那批
    groups = np.unique(serial)                 #   所有不重复的序号 = 所有原始记录
    k = min(SAMPLE_N, len(groups))             #   要抽的记录数（不超过总数）
    keep_groups = rng.choice(groups, k, replace=False)  #   随机抽 k 个序号，不重复
    mask = np.isin(serial, keep_groups)        #   布尔掩码：哪些行的序号在被抽中的里面
    X, y, serial = X[mask], y[mask], serial[mask]      #   按掩码整组保留（整组抽，不在抽样阶段制造泄露）
    print(f"按序号分组抽样后 X: {X.shape}  记录数: {k}")
else:
    print("使用全量数据（不抽样）")              # 没传 SAMPLE_N 就走这里，用全部数据


# ==================== ④ 分组切分器（防泄露核心） ====================
# 编号 42 的所有窗口，你要么全放进训练集，要么全放进测试集，不许拆开。(有了serial，我们就能做分组切分)
# serial 传的是“样本来源的分组标签”，一般是一个长度等于样本数的一维数组，每个元素标记“这条样本属于哪一组”
# 至于“组”具体是编号、名字、还是别的标识符——sklearn 完全不在乎，它只要求：“用这个东西来分组，同一组的样本不许被拆散到训练集和测试集两边。”
# 规律：只要数据存在“一条来源产出多条样本”的情况，就需要用来源的标识来做 groups。
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)  # 分组切分器：按组整组分，不拆散兄弟窗口
tr_idx, te_idx = next(gss.split(X, y, groups=serial))  # 生成一次训练/测试下标(按serial分组)；后面三实验共用，保证公平


def eval_split(Xdata, k, tag):                 # 打包函数：切分→归一化→KNN→打印准确率，省得重复写
    Xtr, Xte = Xdata[tr_idx], Xdata[te_idx]    #   按已定好的下标取训练/测试特征
    ytr, yte = y[tr_idx], y[te_idx]            #   同样取训练/测试标签
    Xtr_n, Xte_n = normalize(Xtr, Xte)         #   归一化（只用训练集 mean/std，防泄露）
    knn = MyKNN(k=k).fit(Xtr_n, ytr)           #   训练KNN（=存数据）
    pred = knn.predict(Xte_n)                  #   预测测试集
    acc = accuracy(yte, pred)                  #   算准确率
    print(f"\n[{tag}] K={k} 分组切分准确率: {acc:.4f}  (测试集 {len(yte)} 条)")
    print(classification_report(yte, pred, labels=LABELS,  # 每类precision/recall/f1
                                target_names=ACTIONS, zero_division=0))  # labels钉死18类；某类预测为0时不报错
    return acc, yte, pred                      #   返回给外面做混淆矩阵用


# ==================== ⑤ 实验A：原始9000维 + 分组切分 ====================

accA, yte, predA = eval_split(X, k=1, tag="实验A 原始9000维")  # 真实泛化准确率（不虚高）


# ==================== ⑥ 实验B：PCA降维（只在训练集fit，防泄露） ====================

Xtr_raw, Xte_raw = X[tr_idx], X[te_idx]        # 按同一分组取训练/测试原始特征
ytr, yte = y[tr_idx], y[te_idx]                # 取标签
pca = PCA(n_components=100, random_state=42)   # 建PCA：把9000维压到100维
pca.fit(Xtr_raw)                               # ★关键修复：只用训练集拟合PCA（不偷看测试集，防泄露）
Xtr_p = pca.transform(Xtr_raw)                 #   用拟合好的PCA变换训练集
Xte_p = pca.transform(Xte_raw)                 #   用同一个PCA变换测试集
print(f"\nPCA 到 100 维（仅在训练集 fit），解释方差占比: "
      f"{pca.explained_variance_ratio_.sum():.4f}")  # 保留了多少信息（通常>0.95）

m = Xtr_p.mean(0, keepdims=True); s = Xtr_p.std(0, keepdims=True); s[s == 0] = 1  # 降维后照旧：算训练集的mean/std
Xtr_pn, Xte_pn = (Xtr_p - m) / s, (Xte_p - m) / s   # 归一化两边
knnB = MyKNN(k=3).fit(Xtr_pn, ytr)             # 训练KNN（这里K=3）
predB = knnB.predict(Xte_pn)                   # 预测
accB = accuracy(yte, predB)                    # 准确率
print(f"\n[实验B PCA100维] K=3 分组切分准确率: {accB:.4f}  (测试集 {len(yte)} 条)")
print(classification_report(yte, predB, labels=LABELS,
                            target_names=ACTIONS, zero_division=0))


# ==================== ⑦ 对照：随机切分（复现虚高，仅作对照） ====================

Xtr_r, Xte_r, ytr_r, yte_r = train_test_split(  # 普通随机切分（会泄露：兄弟窗口可能跨训练/测试）
    X, y, test_size=0.2, random_state=42, stratify=y)  # stratify按类比例切，防某类全进一边
Xtr_rn, Xte_rn = normalize(Xtr_r, Xte_r)        # 归一化
knnR = MyKNN(k=1).fit(Xtr_rn, ytr_r)            # 训练
accR = accuracy(yte_r, knnR.predict(Xte_rn))    # 准确率（虚高）


# ==================== ⑧ 汇总 + 易混动作对 ====================

print("\n" + "=" * 50)
print("汇总（分组切分=真实泛化；随机切分=可能虚高）")
print(f"  随机切分 原始9000维 K=1 : {accR:.4f}  ← 对照，可能泄露虚高")
print(f"  分组切分 原始9000维 K=1 : {accA:.4f}  ← 真实泛化")
print(f"  分组切分 PCA100维  K=3 : {accB:.4f}  ← 降维后(PCA仅训练集fit)")
print(f"  >>> 随机-分组 虚高 ≈ {accR-accA:+.4f}")   # 这个差值=泄露白送了多少准确率

cm = confusion_matrix(yte, predA, labels=LABELS)  # 混淆矩阵(用实验A结果)：行=真实,列=预测,对角=对,非对角=错
errs = []                                          # 收集所有猜错的格子
for i in range(len(ACTIONS)):                      #   遍历真实动作
    for j in range(len(ACTIONS)):                  #     遍历预测动作
        if i != j and cm[i, j] > 0:                #       非对角线 且 有错例
            errs.append((cm[i, j], ACTIONS[i], ACTIONS[j]))  #         记录(次数, 真实, 预测成)
print("\n最容易被混淆的动作对（真实→被预测成）:")
for cnt, a, b in sorted(errs, reverse=True)[:8]:   # 按次数从大到小排，取前8
    print(f"  {a} → {b}: {cnt} 次")                #   打印：哪两个动作最容易混
