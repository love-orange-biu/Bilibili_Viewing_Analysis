import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 0. 基本设置
# =========================

file_path = "bilibili_history.csv"


out_dir = "bilibili_scroll_result"
os.makedirs(out_dir, exist_ok=True)


plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


# =========================
# 1. 读取数据
# =========================
df = pd.read_csv(file_path, encoding="utf-8-sig")

print("原始数据行数：", len(df))
print("原始字段：")
print(df.columns.tolist())

required_cols = [
    "标题",
    "UP主",
    "分区",
    "观看时间",
    "观看进度_秒",
    "视频时长_秒",
    "完成度",
    "是否收藏"
]

missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"缺少必要字段：{missing_cols}")


# =========================
# 2. 数据清洗
# =========================
df["观看时间"] = pd.to_datetime(df["观看时间"], errors="coerce")
df = df.dropna(subset=["观看时间"]).copy()

# 按真实时间顺序排序：从早到晚
df = df.sort_values("观看时间").reset_index(drop=True)

df["分区"] = df["分区"].fillna("未知分区")
df["UP主"] = df["UP主"].fillna("未知UP主")
df["标题"] = df["标题"].fillna("无标题")

for col in ["观看进度_秒", "视频时长_秒", "完成度", "是否收藏"]:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# 有些导出工具会把未观看完记录为 -1，这里修正为 0
df["观看进度_秒"] = df["观看进度_秒"].clip(lower=0)
df["视频时长_秒"] = df["视频时长_秒"].clip(lower=0)

# 重新计算完成度，防止原始完成度出现负数
df["完成度_重新计算"] = np.where(
    df["视频时长_秒"] > 0,
    df["观看进度_秒"] / df["视频时长_秒"],
    0
)

df["完成度_重新计算"] = df["完成度_重新计算"].clip(0, 1)

# 是否快速划走：完成度很低，或者观看时间特别短
df["是否快速划走"] = (
    (df["完成度_重新计算"] < 0.05) |
    (df["观看进度_秒"] <= 5)
).astype(int)

# 是否高完成度观看
df["是否高完成度"] = (df["完成度_重新计算"] >= 0.70).astype(int)

# 是否长时间观看：至少看了 60 秒
df["是否长时间观看"] = (df["观看进度_秒"] >= 60).astype(int)


# =========================
# 3. 构造 reward
# =========================
# reward 越高，说明这个视频越能吸引你
df["reward"] = (
    1.00 * df["完成度_重新计算"]
    + 1.20 * df["是否收藏"]
    + 0.35 * df["是否长时间观看"]
    + 0.25 * df["是否高完成度"]
    - 0.60 * df["是否快速划走"]
)

# 防止极端值影响图形
df["reward"] = df["reward"].clip(-1, 3)


# =========================
# 4. 划分刷视频 session
# =========================
# 如果两条观看记录间隔超过 30 分钟，就认为是新的刷视频会话
df["时间间隔_分钟"] = df["观看时间"].diff().dt.total_seconds().div(60).fillna(0)
df["是否新会话"] = (df["时间间隔_分钟"] > 30).astype(int)
df.loc[0, "是否新会话"] = 1
df["session_id"] = df["是否新会话"].cumsum()

session_summary = df.groupby("session_id").agg(
    开始时间=("观看时间", "min"),
    结束时间=("观看时间", "max"),
    观看条数=("标题", "count"),
    平均reward=("reward", "mean"),
    累计reward=("reward", "sum"),
    平均完成度=("完成度_重新计算", "mean"),
    快速划走次数=("是否快速划走", "sum"),
    收藏次数=("是否收藏", "sum")
).reset_index()

session_summary["持续时间_分钟"] = (
    session_summary["结束时间"] - session_summary["开始时间"]
).dt.total_seconds() / 60

# 找到记录数最多的一次 session，用来画“无限滚动过程图”
best_session_id = session_summary.sort_values("观看条数", ascending=False).iloc[0]["session_id"]
session_df = df[df["session_id"] == best_session_id].copy().reset_index(drop=True)


# =========================
# 5. 模拟多巴胺循环
# =========================
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def add_dopamine_process(data):
    dopamine_list = []
    desire_list = []
    fatigue_list = []

    dopamine = 0.0
    fatigue = 0.0
    fomo = 0.25

    for _, row in data.iterrows():
        reward = row["reward"]

        # 多巴胺有衰减，同时受到当前 reward 刺激
        dopamine = 0.85 * dopamine + reward

        # 疲劳感随刷视频次数增加
        fatigue += 0.02

        # 继续刷欲望：多巴胺越高、FOMO 越高，越想继续；疲劳越高，越想停
        desire = sigmoid(1.15 * dopamine + 1.00 * fomo - 0.75 * fatigue)

        dopamine_list.append(dopamine)
        fatigue_list.append(fatigue)
        desire_list.append(desire)

    data["模拟多巴胺"] = dopamine_list
    data["疲劳感"] = fatigue_list
    data["继续刷欲望"] = desire_list

    return data


session_df = add_dopamine_process(session_df)


# =========================
# 6. 平台视角：类似多臂老虎机的 Q 值估计
# =========================
# 这里的 arm 就是“分区”
arms = sorted(df["分区"].unique())

Q = {arm: 0.0 for arm in arms}
N = {arm: 0 for arm in arms}

q_records = []

for i, row in df.iterrows():
    arm = row["分区"]
    reward = row["reward"]

    N[arm] += 1
    Q[arm] += (reward - Q[arm]) / N[arm]

    q_records.append({
        "step": i + 1,
        "分区": arm,
        "当前reward": reward,
        "该分区累计出现次数": N[arm],
        "该分区Q值估计": Q[arm]
    })

q_df = pd.DataFrame(q_records)


# =========================
# 7. 统计分析
# =========================
category_summary = df.groupby("分区").agg(
    出现次数=("标题", "count"),
    平均reward=("reward", "mean"),
    中位数reward=("reward", "median"),
    平均完成度=("完成度_重新计算", "mean"),
    快速划走率=("是否快速划走", "mean"),
    高完成度率=("是否高完成度", "mean"),
    收藏次数=("是否收藏", "sum")
).reset_index()

# 避免只出现 1、2 次的分区误判，默认只看出现次数 >= 5 的分区
category_summary_filtered = category_summary[category_summary["出现次数"] >= 5].copy()
category_summary_filtered = category_summary_filtered.sort_values("平均reward", ascending=False)

up_summary = df.groupby("UP主").agg(
    出现次数=("标题", "count"),
    平均reward=("reward", "mean"),
    平均完成度=("完成度_重新计算", "mean"),
    收藏次数=("是否收藏", "sum")
).reset_index()

up_summary = up_summary[up_summary["出现次数"] >= 3].sort_values("平均reward", ascending=False)


# =========================
# 8. 保存结果表
# =========================
df.to_csv(os.path.join(out_dir, "01_带reward的B站观看历史.csv"), index=False, encoding="utf-8-sig")
session_df.to_csv(os.path.join(out_dir, "02_最长刷视频会话过程.csv"), index=False, encoding="utf-8-sig")
category_summary_filtered.to_csv(os.path.join(out_dir, "03_分区reward统计.csv"), index=False, encoding="utf-8-sig")
session_summary.to_csv(os.path.join(out_dir, "04_刷视频会话统计.csv"), index=False, encoding="utf-8-sig")
q_df.to_csv(os.path.join(out_dir, "05_分区Q值学习过程.csv"), index=False, encoding="utf-8-sig")
up_summary.to_csv(os.path.join(out_dir, "06_UP主吸引力统计.csv"), index=False, encoding="utf-8-sig")


# =========================
# 9. 画图
# =========================

# 图1：分区平均 reward Top15
top_cat_reward = category_summary_filtered.head(15)

plt.figure(figsize=(10, 6))
plt.bar(top_cat_reward["分区"], top_cat_reward["平均reward"])
plt.xlabel("分区")
plt.ylabel("平均 reward")
plt.title("不同分区对用户的平均吸引力 Top15")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "图1_不同分区平均reward_Top15.png"), dpi=300)
plt.show()


# 图2：观看次数最多的分区 Top15
top_cat_count = category_summary.sort_values("出现次数", ascending=False).head(15)

plt.figure(figsize=(10, 6))
plt.bar(top_cat_count["分区"], top_cat_count["出现次数"])
plt.xlabel("分区")
plt.ylabel("出现次数")
plt.title("B站观看历史中出现次数最多的分区 Top15")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "图2_分区出现次数_Top15.png"), dpi=300)
plt.show()


# 图3：最长 session 中 reward 变化
plt.figure(figsize=(10, 5))
plt.plot(session_df.index + 1, session_df["reward"], marker="o", markersize=3, linewidth=1)
plt.xlabel("本次会话中的观看顺序")
plt.ylabel("reward")
plt.title("最长刷视频会话中的单条视频 reward 变化")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "图3_最长会话reward变化.png"), dpi=300)
plt.show()


# 图4：最长 session 中多巴胺与继续刷欲望
plt.figure(figsize=(10, 5))
plt.plot(session_df.index + 1, session_df["模拟多巴胺"], label="模拟多巴胺")
plt.plot(session_df.index + 1, session_df["继续刷欲望"], label="继续刷欲望")
plt.xlabel("本次会话中的观看顺序")
plt.ylabel("数值")
plt.title("最长刷视频会话中的多巴胺循环模拟")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "图4_多巴胺与继续刷欲望.png"), dpi=300)
plt.show()


# 图5：最长 session 累计 reward
plt.figure(figsize=(10, 5))
plt.plot(session_df.index + 1, session_df["reward"].cumsum())
plt.xlabel("本次会话中的观看顺序")
plt.ylabel("累计 reward")
plt.title("最长刷视频会话中的累计奖励变化")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "图5_最长会话累计reward.png"), dpi=300)
plt.show()


# 图6：刷视频会话长度分布
plt.figure(figsize=(10, 5))
plt.hist(session_summary["观看条数"], bins=30)
plt.xlabel("单次会话观看条数")
plt.ylabel("会话数量")
plt.title("刷视频会话长度分布")
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "图6_会话长度分布.png"), dpi=300)
plt.show()


# 图7：Top 分区的 Q 值学习过程
top_q_categories = category_summary.sort_values("出现次数", ascending=False).head(6)["分区"].tolist()

plt.figure(figsize=(10, 6))
for cat in top_q_categories:
    temp = q_df[q_df["分区"] == cat]
    plt.plot(temp["step"], temp["该分区Q值估计"], label=cat)

plt.xlabel("观看历史顺序")
plt.ylabel("Q 值估计")
plt.title("平台视角：主要分区的 reward 估计学习过程")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(out_dir, "图7_主要分区Q值学习过程.png"), dpi=300)
plt.show()


# =========================
# 10. 输出文字总结
# =========================
print("\n========== 基本结果 ==========")
print("总观看记录数：", len(df))
print("时间范围：", df["观看时间"].min(), "至", df["观看时间"].max())
print("识别出的刷视频会话数：", session_summary["session_id"].nunique())
print("最长会话 ID：", best_session_id)
print("最长会话观看条数：", len(session_df))
print("最长会话开始时间：", session_df["观看时间"].min())
print("最长会话结束时间：", session_df["观看时间"].max())

print("\n========== 平均 reward 最高的分区 Top10 ==========")
print(
    category_summary_filtered[
        ["分区", "出现次数", "平均reward", "平均完成度", "快速划走率", "收藏次数"]
    ].head(10)
)

print("\n========== 出现次数最多的分区 Top10 ==========")
print(
    category_summary.sort_values("出现次数", ascending=False)[
        ["分区", "出现次数", "平均reward", "平均完成度"]
    ].head(10)
)

print("\n========== 平均 reward 最高的 UP主 Top10 ==========")
print(
    up_summary[
        ["UP主", "出现次数", "平均reward", "平均完成度", "收藏次数"]
    ].head(10)
)

print("\n结果文件已保存到文件夹：", out_dir)