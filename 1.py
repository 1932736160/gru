import pandas as pd
import numpy as np
import os  # 新增：导入Python内置的os库（用于获取文件路径）

# ---------------------- 1. 配置生成规则（贴近真实车流量规律） ----------------------
start_date = "2025-10-10"  # 数据起始日期
end_date = "2025-12-10"    # 数据结束日期（30天，共720条每小时记录）
freq = "30T"                 # 数据频率：每小时1条（H=小时，也可改15T=15分钟）

# 车流量规律配置（模拟真实场景）
peak_hours_morning = [7, 8, 9]    # 早高峰：7-9点
peak_hours_evening = [17, 18, 19] # 晚高峰：17-19点
low_hours = [0, 1, 2, 3, 4, 5]    # 低峰期：凌晨0-5点
workday_peak_value = [200, 300]   # 修复：工作日高峰车流量范围（250到300）
weekend_peak_value = [180, 250]   # 修复：周末高峰车流量范围（180到220）
low_value = [10, 50]              # 修复：低峰期车流量范围（20到50）
normal_value = [100, 150]         # 修复：平峰期车流量范围（100到180）
# ---------------------- 2. 生成时间序列 ----------------------
date_range = pd.date_range(start=start_date, end=end_date, freq=freq, inclusive="left")
df = pd.DataFrame({"time": date_range})

# ---------------------- 3. 生成符合规律的车流量num ----------------------
np.random.seed(42)  # 固定随机种子，让每次生成的数据一致（方便测试）
num_list = []

for idx, row in df.iterrows():
    hour = row["time"].hour          # 当前小时
    dayofweek = row["time"].dayofweek # 当前星期（0=周一，6=周日）
    is_weekend = 1 if dayofweek >=5 else 0 # 是否周末
    
    # 根据时间和日期生成车流量
    if hour in peak_hours_morning or hour in peak_hours_evening:
        # 高峰时段
        if is_weekend:
            num = np.random.randint(weekend_peak_value[0], weekend_peak_value[1])
        else:
            num = np.random.randint(workday_peak_value[0], workday_peak_value[1])
    elif hour in low_hours:
        # 低峰时段
        num = np.random.randint(low_value[0], low_value[1])
    else:
        # 平峰时段
        num = np.random.randint(normal_value[0], normal_value[1])
    
    num_list.append(num)

# 添加车流量列到DataFrame
df["num"] = num_list

# ---------------------- 4. 保存为CSV文件 ----------------------
df.to_csv("traffic_test.csv", index=False, encoding="utf-8")
print(f"✅ 模拟数据集生成成功！")
print(f"📊 数据规模：{len(df)} 条记录（{start_date} 到 {end_date} 每半时1条）")
print(f"📁 文件保存路径：{os.getcwd()}/traffic_test.csv")
print(f"🔍 数据前5行：")
print(df.head())