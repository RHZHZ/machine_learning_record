"""
W3 教学：数据工具（Pandas + Matplotlib）
用一份"行人过街"小数据，走完 读→看→筛→补缺失→合并→画图 全流程。
新手重点：不用记语法，跑一遍、改一遍、看懂每行在干嘛就够。
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']   # 中文字体，防豆腐块
plt.rcParams["axes.unicode_minus"] = False

# ---------- 第1步：造一份"脏"数据（真实数据就是这样：有缺失、有重复、散在两处） ----------
#  pedestrians.csv：每个行人的基本信息。注意有意放了 NaN（缺失）和重复行
pedestrians = pd.DataFrame({
    "ped_id":   [1, 2, 3, 4, 5, 5, 7],          # 行人编号（5 故意重复）
    "age":      [25, 40, None, 33, 50, 50, 19], # 年龄（3号缺失=None）
    "crossing": [1, 0, 1, 0, 1, 1, 0],          # 是否过马路：1=过, 0=不过
})
pedestrians.to_csv("pedestrians.csv", index=False)  # 存成文件，模拟"从硬盘读"

#  tracks.csv：每个行人的轨迹长度（出现多少帧）。7号在这里没有记录
tracks = pd.DataFrame({
    "ped_id": [1, 2, 3, 4, 5, 6],
    "frames": [30, 12, 45, 8, 60, 20],
})
tracks.to_csv("tracks.csv", index=False)

# ---------- 第2步：读（Pandas 读 CSV，一张表就是一个 DataFrame） ----------
df = pd.read_csv("pedestrians.csv")   # 读进来
print("【读进来长这样】")
print(df)
print("形状:", df.shape, "（行, 列）\n")

# ---------- 第3步：看（先摸清数据有没有坑） ----------
print("【缺失值统计】每列有几个空:")
print(df.isna().sum())          # isna 判断空，sum 数个数
print()
print("【类别分布】过/不过各几个:")
print(df["crossing"].value_counts())   # 数每个取值出现几次——你 W2 用过
print()

# ---------- 第4步：筛（挑出"要过马路"的行人） ----------
crossers = df[df["crossing"] == 1]     # df["crossing"]==1 得到一列 True/False，方括号按它筛选
print("【只保留过马路的人】")
print(crossers)
print()

# ---------- 第5步：补缺失 + 去重（清洗的两大动作） ----------
df["age"] = df["age"].fillna(df["age"].median())  # 缺失的年龄用中位数补上
df = df.drop_duplicates()                          # 去掉完全重复的行（那个重复的5号）
print("【清洗后：缺失已补、重复已删】")
print(df)
print("清洗前行数 7 → 清洗后:", len(df), "\n")

# ---------- 第6步：合并（把两张表按 ped_id 拼一起，像 Excel 的 VLOOKUP） ----------
merged = pd.merge(df, tracks, on="ped_id", how="left")  # 左连接：以 df 为主，轨迹对不上就留空
print("【两张表按 ped_id 合并后】")
print(merged)
print("合并后形状:", merged.shape, "\n")

# ---------- 第7步：画图（一堆数字看不出规律，画出来一眼就懂） ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# 图1：过/不过马路的数量对比（柱状图）
counts = merged["crossing"].value_counts().sort_index()
axes[0].bar(["不过(0)", "过(1)"], [counts.get(0, 0), counts.get(1, 0)])
axes[0].set_title("类别数量分布（看类别平不平衡）")
axes[0].set_ylabel("人数")

# 图2：每个行人的轨迹长度（柱状图）
axes[1].bar(merged["ped_id"].astype(str), merged["frames"])
axes[1].set_title("轨迹长度分布（看帧数差异）")
axes[1].set_xlabel("行人编号")
axes[1].set_ylabel("帧数")

plt.tight_layout()
plt.savefig("w3_fig.png", dpi=100)
print("✅ 图已保存：w3_fig.png（这就是 W3 验收要的'可复现一张图'）")

# ---------- 附：Git 是干嘛的（概念，不写代码） ----------
print("""
【Git 三步走，类比游戏存档】
  git init              # 开个新存档
  git add w3_learn.py w3_fig.png   # 选要存的东西
  git commit -m "W3: 数据清洗+画图跑通"  # 存个档，写一句这次干了啥
  git log               # 看所有存档记录（验收要能看到这条）
开分支试新功能： git branch feature/plot → 改完 git merge 合回来
""")
