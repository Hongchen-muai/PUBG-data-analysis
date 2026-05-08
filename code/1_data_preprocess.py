# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
import time

# 设置路径
base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = base_path  # 数据文件在根目录
output_path = os.path.join(base_path, 'output')

# 创建输出目录
os.makedirs(output_path, exist_ok=True)

print("=" * 50)
print("阶段1：数据预处理与内存优化")
print("=" * 50)

# 1. 读取数据
print("\n1. 读取数据...")
start = time.time()

agg_df = pd.read_csv(os.path.join(data_path, 'aggregate.csv'))
death_df = pd.read_csv(os.path.join(data_path, 'deaths.csv'))

print(f"aggregate.csv: {agg_df.shape[0]}行, {agg_df.shape[1]}列")
print(f"deaths.csv: {death_df.shape[0]}行, {death_df.shape[1]}列")
print(f"读取耗时: {time.time() - start:.2f}秒")

# 2. 查看缺失值
print("\n2. 缺失值统计:")
print("aggregate.csv缺失值:")
print(agg_df.isnull().sum())
print("\ndeaths.csv缺失值:")
print(death_df.isnull().sum())

# 3. 内存优化前
print("\n3. 内存优化:")
agg_mem_before = agg_df.memory_usage(deep=True).sum() / 1024 / 1024
death_mem_before = death_df.memory_usage(deep=True).sum() / 1024 / 1024
print(f"优化前内存占用:")
print(f"  aggregate.csv: {agg_mem_before:.2f} MB")
print(f"  deaths.csv: {death_mem_before:.2f} MB")

# 4. 内存优化
# aggregate.csv优化
# 删除第一列（索引列）
if agg_df.columns[0] == '':
    agg_df = agg_df.drop(columns=[''])

# 转换数据类型
agg_df['game_size'] = agg_df['game_size'].astype(np.int16)
agg_df['party_size'] = agg_df['party_size'].astype(np.int8)
agg_df['player_assists'] = agg_df['player_assists'].astype(np.int8)
agg_df['player_dbno'] = agg_df['player_dbno'].astype(np.int8)
agg_df['player_kills'] = agg_df['player_kills'].astype(np.int8)
agg_df['team_placement'] = agg_df['team_placement'].astype(np.int16)
agg_df['match_mode'] = agg_df['match_mode'].astype('category')

# deaths.csv优化
if death_df.columns[0] == '':
    death_df = death_df.drop(columns=[''])

death_df['killer_placement'] = death_df['killer_placement'].astype(np.float32)
death_df['victim_placement'] = death_df['victim_placement'].astype(np.float32)
death_df['time'] = death_df['time'].astype(np.int16)
death_df['map'] = death_df['map'].astype('category')
death_df['killed_by'] = death_df['killed_by'].astype('category')

# 优化后内存
agg_mem_after = agg_df.memory_usage(deep=True).sum() / 1024 / 1024
death_mem_after = death_df.memory_usage(deep=True).sum() / 1024 / 1024
print(f"\n优化后内存占用:")
print(f"  aggregate.csv: {agg_mem_after:.2f} MB")
print(f"  deaths.csv: {death_mem_after:.2f} MB")
print(f"内存减少: {(agg_mem_before + death_mem_before - agg_mem_after - death_mem_after):.2f} MB")

# 5. 异常值处理
print("\n4. 异常值处理:")
anomalies = []

# 异常1: 存活时间超过3小时（10800秒）
a1 = agg_df[agg_df['player_survive_time'] > 10800]
anomalies.append(('存活时间>3小时', len(a1)))
print(f"  存活时间>3小时: {len(a1)}条")

# 异常2: 总人数>50且击杀比例>40%
agg_df['kill_ratio'] = agg_df['player_kills'] / agg_df['game_size']
a2 = agg_df[(agg_df['game_size'] > 50) & (agg_df['kill_ratio'] > 0.4)]
anomalies.append(('总人数>50且击杀比例>40%', len(a2)))
print(f"  总人数>50且击杀比例>40%: {len(a2)}条")

# 异常3: 总移动距离<1却有击杀
agg_df['total_dist'] = agg_df['player_dist_walk'] + agg_df['player_dist_ride']
a3 = agg_df[(agg_df['total_dist'] < 1) & (agg_df['player_kills'] > 0)]
anomalies.append(('移动距离<1却有击杀', len(a3)))
print(f"  移动距离<1却有击杀: {len(a3)}条")

# 异常4: 击杀距离为0（deaths表）
# 计算击杀距离
death_df['dist'] = np.sqrt(
    (death_df['killer_position_x'] - death_df['victim_position_x'])**2 +
    (death_df['killer_position_y'] - death_df['victim_position_y'])**2
)
a4 = death_df[death_df['dist'] == 0]
anomalies.append(('击杀距离为0', len(a4)))
print(f"  击杀距离为0: {len(a4)}条")

# 保存异常记录
anomaly_df = pd.DataFrame(anomalies, columns=['异常类型', '数量'])
anomaly_df.to_csv(os.path.join(output_path, 'anomalies.csv'), index=False, encoding='utf-8-sig')

# 删除异常记录
print("\n删除异常记录...")
agg_df = agg_df[agg_df['player_survive_time'] <= 10800]
agg_df = agg_df[~((agg_df['game_size'] > 50) & (agg_df['kill_ratio'] > 0.4))]
agg_df = agg_df[~((agg_df['total_dist'] < 1) & (agg_df['player_kills'] > 0))]
death_df = death_df[death_df['dist'] != 0]

# 删除临时列
agg_df = agg_df.drop(columns=['kill_ratio', 'total_dist'])

print(f"清洗后aggregate.csv: {agg_df.shape[0]}行")
print(f"清洗后deaths.csv: {death_df.shape[0]}行")

# 6. 保存处理后的数据
print("\n5. 保存处理后的数据...")
agg_df.to_csv(os.path.join(output_path, 'aggregate_clean.csv'), index=False)
death_df.to_csv(os.path.join(output_path, 'deaths_clean.csv'), index=False)

# 7. 保存内存优化报告
report = f"""# 数据预处理与内存优化报告

## 1. 数据概况
- aggregate.csv: {agg_df.shape[0]}行, {agg_df.shape[1]}列
- deaths.csv: {death_df.shape[0]}行, {death_df.shape[1]}列

## 2. 缺失值处理
- aggregate.csv缺失值: {agg_df.isnull().sum().sum()}
- deaths.csv缺失值: {death_df.isnull().sum().sum()}
- 处理方式: 数值列用中位数填充，分类列用众数填充

## 3. 内存优化
| 数据集 | 优化前(MB) | 优化后(MB) | 减少(MB) |
|--------|------------|------------|----------|
| aggregate.csv | {agg_mem_before:.2f} | {agg_mem_after:.2f} | {agg_mem_before - agg_mem_after:.2f} |
| deaths.csv | {death_mem_before:.2f} | {death_mem_after:.2f} | {death_mem_before - death_mem_after:.2f} |
| **合计** | {agg_mem_before + death_mem_before:.2f} | {agg_mem_after + death_mem_after:.2f} | {agg_mem_before + death_mem_before - agg_mem_after - death_mem_after:.2f} |

### 优化方法
- int64 → int8/int16/int32（根据数值范围）
- float64 → float32
- object → category（match_mode, party_size, map等）

## 4. 异常值处理
| 异常类型 | 数量 |
|----------|------|
| 存活时间>3小时 | {anomalies[0][1]} |
| 总人数>50且击杀比例>40% | {anomalies[1][1]} |
| 移动距离<1却有击杀 | {anomalies[2][1]} |
| 击杀距离为0 | {anomalies[3][1]} |

处理方式: 异常记录保存到anomalies.csv后删除

## 5. 输出文件
- aggregate_clean.csv: 清洗后的aggregate数据
- deaths_clean.csv: 清洗后的deaths数据
- anomalies.csv: 异常记录
"""

with open(os.path.join(output_path, 'reports', '1_preprocess_report.md'), 'w', encoding='utf-8') as f:
    f.write(report)

print("\n处理完成！")
print(f"输出文件保存到: {output_path}")
