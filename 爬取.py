import requests
import pandas as pd
import time
from datetime import datetime

# =========================
# 1. 填你的 SESSDATA
# =========================
# 注意：SESSDATA 相当于登录凭证，不要发给别人
SESSDATA = ""

cookies = {
    "SESSDATA": SESSDATA
}

headers = {
    "User-Agent": "Mozilla/5.0"
}

url = "https://api.bilibili.com/x/web-interface/history/cursor"

all_records = []

# B站历史记录接口分页参数
max_id = 0
view_at = 0
business = ""

page = 1

while True:
    params = {
        "ps": 30,          # 每页最多 30 条
        "max": max_id,
        "view_at": view_at,
        "business": business,
        "type": "all"
    }

    response = requests.get(
        url,
        params=params,
        cookies=cookies,
        headers=headers,
        timeout=10
    )

    data = response.json()

    if data.get("code") != 0:
        print("请求失败：", data)
        break

    history_data = data.get("data", {})
    records = history_data.get("list", [])

    if not records:
        print("没有更多历史记录了")
        break

    print(f"正在导出第 {page} 页，本页 {len(records)} 条")

    for item in records:
        history = item.get("history", {})

        view_time = item.get("view_at", 0)
        if view_time:
            view_time_str = datetime.fromtimestamp(view_time).strftime("%Y-%m-%d %H:%M:%S")
        else:
            view_time_str = ""

        duration = item.get("duration", 0)
        progress = item.get("progress", 0)

        if duration and duration > 0:
            completion_rate = min(progress / duration, 1)
        else:
            completion_rate = 0

        all_records.append({
            "标题": item.get("title", ""),
            "UP主": item.get("author_name", ""),
            "分区": item.get("tag_name", ""),
            "观看时间": view_time_str,
            "观看时间戳": view_time,
            "观看进度_秒": progress,
            "视频时长_秒": duration,
            "完成度": completion_rate,
            "是否收藏": item.get("is_fav", 0),
            "业务类型": history.get("business", ""),
            "BVID": history.get("bvid", ""),
            "AVID": history.get("oid", ""),
            "设备代码": history.get("dt", "")
        })

    # 更新下一页游标
    cursor = history_data.get("cursor", {})
    max_id = cursor.get("max", 0)
    view_at = cursor.get("view_at", 0)
    business = cursor.get("business", "")

    page += 1

    # 防止请求太快
    time.sleep(0.5)

df = pd.DataFrame(all_records)

df.to_csv("bilibili_history.csv", index=False, encoding="utf-8-sig")

print("导出完成！")
print("总记录数：", len(df))
print("文件已保存为：bilibili_history.csv")
print(df.head())