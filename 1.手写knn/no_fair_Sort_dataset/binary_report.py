"""
binary_report.py —— W5「评估与分类」验收产出：二分类评估报告模板
基于你自己的 MyKNN（核心一字不改，只加了一个 predict_proba）
跑法: python binary_report.py
"""

import numpy as np
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_auc_score, average_precision_score)


# ========== 你的 MyKNN：fit/predict/_predict 一字不改，只多一个 predict_proba ==========
class MyKNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        self.pos_label = 1                     # ★新增：记住正类是哪个（二分类用）
        return self

    def predict(self, X):
        return np.array([self._predict(x) for x in np.array(X)])

    def _predict(self, x):
        d = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
        idx = np.argsort(d)[:self.k]
        return Counter(self.y_train[idx]).most_common(1)[0][0]

    # ★唯一新增的方法：把"K个邻居里正类的票占比"当作概率分数，供ROC/阈值使用
    def predict_proba(self, X):
        out = []
        for x in np.array(X):
            d = np.sqrt(np.sum((self.X_train - x) ** 2, axis=1))
            idx = np.argsort(d)[:self.k]
            out.append(np.mean(self.y_train[idx] == self.pos_label))
        return np.array(out)


def normalize(X_train, X_test):
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


# ========== ① 造一个"类别不平衡"的二分类小数据（正类少、负类多） ==========
# 用水果甜度类比：两个特征(甜度指标1/2)，正类(甜=1)少，负类(不甜=0)多
rng = np.random.RandomState(42)
n_neg, n_pos = 900, 100                        # 9:1 不平衡，故意的
neg = rng.multivariate_normal([2, 2], [[1, 0], [0, 1]], n_neg)  # 负类簇
pos = rng.multivariate_normal([4, 4], [[1, 0], [0, 1]], n_pos)  # 正类簇
X = np.vstack([neg, pos])
y = np.array([0] * n_neg + [1] * n_pos)
print("=" * 55)
print("① 数据集协议")
print(f"   总样本 {len(y)}  负类(0)={n_neg}  正类(1)={n_pos}  "
      f"正类占比 {y.mean():.2%}  ← 明显不平衡")

# ========== ② 分层切分 + 归一化（分层=stratify 保持比例） ==========
Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
Xtr_n, Xte_n = normalize(Xtr, Xte)

# ========== ③ 训练 + 预测（用你的 MyKNN） ==========
knn = MyKNN(k=5).fit(Xtr_n, ytr)
proba = knn.predict_proba(Xte_n)               # 连续分数
y_pred = (proba >= 0.5).astype(int)            # 阈值0.5 判定

# ========== ④ 混淆矩阵（四格绝对数） ==========
cm = confusion_matrix(yte, y_pred, labels=[0, 1])
TN, FP, FN, TP = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
print("=" * 55)
print("② 混淆矩阵(阈值=0.5)   行=真实 列=预测")
print(f"          预测0   预测1")
print(f"  真实0    {TN:>4}    {FP:>4}")
print(f"  真实1    {FN:>4}    {TP:>4}")

# ========== ⑤ 核心指标：每类 P/R/F1 + macro/weighted ==========
print("=" * 55)
print("③ 分类报告（每类 P/R/F1 + 宏平均/加权平均）")
print(classification_report(yte, y_pred, labels=[0, 1],
                            target_names=["不甜(0)", "甜(1)"], zero_division=0))

# ========== ⑥ 阈值相关：ROC-AUC、AP ==========
print("=" * 55)
print("④ 阈值相关指标")
print(f"   ROC-AUC = {roc_auc_score(yte, proba):.4f}   （不看阈值，排序能力）")
print(f"   AP(PR-AUC) = {average_precision_score(yte, proba):.4f}   （不平衡时更该看它）")

# ========== ⑦ 类别不平衡专项说明（W5 最低完成线的采分点） ==========
print("=" * 55)
print("⑤ 类别不平衡专项：为什么 Accuracy 会骗人")
acc = (yte == y_pred).mean()
acc_majority = (yte == 0).mean()               # 全猜负类(多数类)的准确率
# 正类 F1
prec = TP / (TP + FP) if (TP + FP) else 0
rec = TP / (TP + FN) if (TP + FN) else 0
f1_pos = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
print(f"   模型 Accuracy        = {acc:.4f}")
print(f"   '全猜多数类' Accuracy = {acc_majority:.4f}   ← 啥也没学也有这么高")
print(f"   正类 Precision={prec:.4f}  Recall={rec:.4f}  F1={f1_pos:.4f}")
print("   >> 结论：不平衡时 Accuracy 被多数类撑高，掩盖了少数类判不好；")
print("      所以要看正类 F1 / macro-F1 / PR-AUC，而不是只看 Accuracy。")

# ========== ⑧ 阈值权衡小演示 ==========
print("=" * 55)
print("⑥ 阈值权衡（阈值↑ → Precision↑ Recall↓）")
for thr in [0.3, 0.5, 0.7]:
    yp = (proba >= thr).astype(int)
    tp = ((yp == 1) & (yte == 1)).sum()
    fp = ((yp == 1) & (yte == 0)).sum()
    fn = ((yp == 0) & (yte == 1)).sum()
    p = tp / (tp + fp) if (tp + fp) else 0
    r = tp / (tp + fn) if (tp + fn) else 0
    print(f"   阈值={thr:.1f}  Precision={p:.3f}  Recall={r:.3f}")
print("=" * 55)
