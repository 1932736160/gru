import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os  # 新增：用于创建文件夹
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ---------------------- 1. 环境配置（适配你的数据集+中文显示） ----------------------
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 中文正常显示
plt.rcParams['axes.unicode_minus'] = False  # 负号正常显示
# 数据集生成时的核心规律（复用相同参数，让特征提取更精准）
PEAK_HOURS_MORNING = [7, 8, 9]    # 早高峰（和数据集一致）
PEAK_HOURS_EVENING = [17, 18, 19] # 晚高峰（和数据集一致）
LOW_HOURS = [0, 1, 2, 3, 4, 5]    # 低峰期（和数据集一致）

# ---------------------- 新增：创建图片保存文件夹 ----------------------
plot_dir = "visualization_plots"  # 图片文件夹名称
if not os.path.exists(plot_dir):  # 如果文件夹不存在，自动创建
    os.makedirs(plot_dir)
print(f"📁 图片将保存到：{os.path.abspath(plot_dir)}")  # 打印文件夹绝对路径

# ---------------------- 2. 数据读取与清洗（适配 time+num 列） ----------------------
# 读取你的数据集（和脚本同目录）
df = pd.read_csv("traffic_test.csv")
# 转换时间格式+确保时间有序（时序数据核心要求）
df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)

# 清洗异常值（按数据集生成规则，车流量10-300，超出则视为异常）
df = df[(df["num"] >= 10) & (df["num"] <= 300)]
print(f"📊 数据加载完成！")
print(f"✅ 有效数据量：{len(df)} 条（每30分钟1条，覆盖30天）")
print(f"⏰ 时间范围：{df['time'].min()} ~ {df['time'].max()}")
print(f"🚗 车流量统计：均值={df['num'].mean():.1f} 辆，高峰均值={df[df['time'].dt.hour.isin(PEAK_HOURS_MORNING+PEAK_HOURS_EVENING)]['num'].mean():.1f} 辆")

# ---------------------- 3. 特征工程（精准匹配数据集生成规律） ----------------------
# 提取数据集生成时用到的核心特征（让模型学习到真实规律）
df["hour"] = df["time"].dt.hour  # 小时（匹配高峰/低峰划分）
# 2. 对小时做独热编码（生成24列，prefix="hour"表示列名前缀）
hour_onehot = pd.get_dummies(df["hour"], prefix="hour")  # 结果：hour_0, hour_1, ..., hour_23
# 3. 把独热编码列合并到原数据框（axis=1表示横向合并）
df = pd.concat([df, hour_onehot], axis=1)
df["dayofweek"] = df["time"].dt.dayofweek  # 星期（0=周一，6=周日）
df["is_weekend"] = df["dayofweek"].apply(lambda x: 1 if x >= 5 else 0)  # 是否周末（匹配数据集周末规律）
df["is_peak_hour"] = df["hour"].apply(lambda x: 1 if x in PEAK_HOURS_MORNING + PEAK_HOURS_EVENING else 0)  # 是否高峰（匹配数据集高峰规则）
df["is_low_hour"] = df["hour"].apply(lambda x: 1 if x in LOW_HOURS else 0)  # 是否低峰（补充特征）
# 特征工程部分添加
df["num_rolling_mean"] = df["num"].rolling(window=4).mean().fillna(df["num"].mean())  # 前2小时平均（4个30分钟步）
# 4. 更新特征列表（删除原有的"hour"列，换成24个独热编码列）
features = ["num",  "is_weekend", "is_peak_hour", "is_low_hour", "num_rolling_mean"]+ list(hour_onehot.columns)  # 新增24个小时独热特征
data = df[features].values

# ---------------------- 4. 数据预处理（适配30分钟频率） ----------------------
# 归一化：所有特征缩放到[0,1]（GRU对数据范围敏感，必须做）
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# 时序窗口构建：每30分钟1条，用「前24个时间步（12小时）」预测「下1个时间步（30分钟）」
# 理由：12小时能覆盖完整的早高峰/晚高峰周期，贴合数据规律
seq_length = 24
def create_sequences(data, seq_len):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])  # 输入：前24个时间步的所有特征
        y.append(data[i+seq_len, 0]) # 输出：下1个时间步的车流量（num在第0列）
    return np.array(X), np.array(y)

X, y = create_sequences(data_scaled, seq_length)
print(f"\n🔧 时序窗口构建完成！")
print(f"输入形状：{X.shape} → （样本数：{X.shape[0]}，时间步长：{X.shape[1]}，特征数：{X.shape[2]}）")
print(f"输出形状：{y.shape} → （预测目标数：{y.shape[0]}）")

# 划分训练/测试集：时序数据不打乱（shuffle=False），测试集占20%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)

# ---------------------- 5. 搭建 GRU 模型（适配数据规律） ----------------------
model = Sequential([
    # 第一层GRU：捕捉短期时序规律，return_sequences=True传递序列给下一层
    GRU(units=64, return_sequences=True, input_shape=(seq_length, X.shape[2])),
    Dropout(0.2),  # 防止过拟合（数据集规律明确，不用太高dropout）
    
    # 第二层GRU：捕捉长期时序规律（比如12小时内的高峰变化）
    GRU(units=32),
    Dropout(0.2),
    
    # 输出层：预测1个值（下30分钟车流量）
    Dense(1)
])

# 编译模型：Adam优化器（默认学习率0.001），MSE损失（适合回归任务）
model.compile(optimizer="adam", loss="mse")

# 回调函数：防止过拟合+动态调整学习率
callbacks = [
    # 早停：验证损失连续5轮不下降则停止，恢复最优权重
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    # 学习率调整：验证损失连续3轮不下降，学习率减半
    ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, verbose=1)
]

# 打印模型结构
print("\n🚀 GRU 模型结构摘要：")
model.summary()

# ---------------------- 6. 训练模型（GPU自动加速） ----------------------
print("\n📌 开始训练模型（适配30分钟车流量数据）...")
history = model.fit(
    X_train, y_train,
    epochs=50,          # 最大训练轮数（早停会提前终止）
    batch_size=32,      # 批次大小（适配GPU显存，32合适）
    validation_data=(X_test, y_test),
    callbacks=callbacks,
    verbose=1
)

# ---------------------- 7. 模型评估（精准计算误差） ----------------------
# 预测测试集
y_pred_scaled = model.predict(X_test, verbose=0)

# 反归一化：还原为真实车流量（因归一化含多特征，需构造对应形状）
# 真实值反归一化
y_test_reshaped = np.zeros((len(y_test), data_scaled.shape[1]))
y_test_reshaped[:, 0] = y_test  # 只保留车流量列
y_test_real = scaler.inverse_transform(y_test_reshaped)[:, 0]

# 预测值反归一化
y_pred_reshaped = np.zeros((len(y_pred_scaled), data_scaled.shape[1]))
y_pred_reshaped[:, 0] = y_pred_scaled.flatten()
y_pred_real = scaler.inverse_transform(y_pred_reshaped)[:, 0]

# 计算评估指标（贴合车流量场景，重点看MAE）
mae = mean_absolute_error(y_test_real, y_pred_real)
mse = mean_squared_error(y_test_real, y_pred_real)
rmse = np.sqrt(mse)
print(f"\n📊 模型评估结果（针对30分钟车流量预测）：")
print(f"平均绝对误差（MAE）：{mae:.2f} 辆 → 预测与真实值的平均偏差")
print(f"均方误差（MSE）：{mse:.2f}")
print(f"均方根误差（RMSE）：{rmse:.2f} 辆")

# ---------------------- 8. 可视化（保存到文件夹+窗口预览） ----------------------
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# 子图1：训练损失变化
axes[0,0].plot(history.history["loss"], label="训练损失", color="#1f77b4", linewidth=2)
axes[0,0].plot(history.history["val_loss"], label="验证损失", color="#ff7f0e", linewidth=2)
axes[0,0].set_title("训练损失 vs 验证损失", fontsize=14)
axes[0,0].set_xlabel("训练轮数（Epoch）")
axes[0,0].set_ylabel("MSE 损失")
axes[0,0].legend()
axes[0,0].grid(alpha=0.3)

# 子图2：整体预测效果（前200个测试样本）
axes[0,1].plot(y_test_real[:200], label="真实车流量", color="#1f77b4", linewidth=2)
axes[0,1].plot(y_pred_real[:200], label="预测车流量", color="#ff7f0e", linewidth=2, linestyle="--")
axes[0,1].set_title("车流量预测对比（前200个测试样本）", fontsize=14)
axes[0,1].set_xlabel("时间步（每步30分钟）")
axes[0,1].set_ylabel("车流量（辆）")
axes[0,1].legend()
axes[0,1].grid(alpha=0.3)

# 子图3：高峰时段预测效果（筛选测试集中的高峰样本）
test_time = df.iloc[-len(y_test):]["time"]  # 测试集对应的时间
peak_mask = test_time.dt.hour.isin(PEAK_HOURS_MORNING + PEAK_HOURS_EVENING)  # 高峰时段掩码
peak_indices = np.where(peak_mask)[0][:100]  # 取前100个高峰样本
axes[1,0].plot(y_test_real[peak_indices], label="真实高峰车流量", color="#2ca02c", linewidth=2)
axes[1,0].plot(y_pred_real[peak_indices], label="预测高峰车流量", color="#d62728", linewidth=2, linestyle="--")
axes[1,0].set_title("高峰时段预测对比（前100个高峰样本）", fontsize=14)
axes[1,0].set_xlabel("高峰时段样本索引")
axes[1,0].set_ylabel("车流量（辆）")
axes[1,0].legend()
axes[1,0].grid(alpha=0.3)

# 子图4：误差分布（看预测偏差的集中程度）
error = y_test_real - y_pred_real
axes[1,1].hist(error, bins=30, color="#9467bd", alpha=0.7)
axes[1,1].axvline(x=0, color="red", linestyle="--", linewidth=2, label="无偏差线")
axes[1,1].set_title(f"预测误差分布（平均偏差：{mae:.2f}辆）", fontsize=14)
axes[1,1].set_xlabel("误差（真实值 - 预测值）")
axes[1,1].set_ylabel("样本数")
axes[1,1].legend()
axes[1,1].grid(alpha=0.3)

# 调整子图间距，避免标签重叠
plt.tight_layout()

# ---------------------- 核心修改：保存图片到文件夹 ----------------------
plot_path = os.path.join(plot_dir, "traffic_prediction_results.png")  # 图片路径+文件名
plt.savefig(
    plot_path,
    dpi=200,  # 分辨率300dpi（高清）
    bbox_inches="tight"  # 自动调整边界，避免标签被截断
)
print(f"\n✅ 可视化图已保存到：{plot_path}")

# 显示窗口预览（关闭窗口不影响已保存的文件）
plt.show()
plt.close('all')  # 关闭窗口，释放资源

# ---------------------- 9. 保存模型（后续可直接复用） ----------------------
print(f"\n💾 开始保存模型...")
model.save("traffic_gru_model_30min.h5")
print(f"✅ 模型已保存为：traffic_gru_model_30min.h5")
print(f"📌 复用命令：")
print(f"from tensorflow.keras.models import load_model")
print(f"model = load_model('traffic_gru_model_30min.h5')")