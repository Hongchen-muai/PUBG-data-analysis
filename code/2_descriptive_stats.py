# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings('ignore')

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 设置路径
base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_path = os.path.join(base_path, 'output')
plots_path = os.path.join(output_path, 'plots')

# 读取清洗后的数据
print("读取数据...")
agg_df = pd.read_csv(os.path.join(output_path, 'aggregate_clean.csv'))
death_df = pd.read_csv(os.path.join(output_path, 'deaths_clean.csv'))

print("=" * 50)
print("阶段2：描述性统计分析")
print("=" * 50)

# 1. 中心趋势度量
print("\n1. 中心趋势度量:")
num_cols = ['player_kills', 'player_dmg', 'player_survive_time', 
            'player_dist_walk', 'player_dist_ride', 'team_placement']

stats = []
for col in num_cols:
    mean_val = agg_df[col].mean()
    median_val = agg_df[col].median()
    mode_val = agg_df[col].mode()[0]
    stats.append({
        '字段': col,
        '均值': f"{mean_val:.2f}",
        '中位数': f"{median_val:.2f}",
        '众数': f"{mode_val:.2f}"
    })
    print(f"{col}: 均值={mean_val:.2f}, 中位数={median_val:.2f}, 众数={mode_val:.2f}")

stats_df = pd.DataFrame(stats)

# 2. 离散程度分析
print("\n2. 离散程度分析:")
dispersion = []
for col in num_cols:
    min_val = agg_df[col].min()
    max_val = agg_df[col].max()
    range_val = max_val - min_val
    q1 = agg_df[col].quantile(0.25)
    q3 = agg_df[col].quantile(0.75)
    iqr = q3 - q1
    var_val = agg_df[col].var()
    std_val = agg_df[col].std()
    cv_val = (std_val / agg_df[col].mean()) * 100 if agg_df[col].mean() != 0 else 0
    
    dispersion.append({
        '字段': col,
        '最小值': f"{min_val:.2f}",
        '最大值': f"{max_val:.2f}",
        '极差': f"{range_val:.2f}",
        'Q1': f"{q1:.2f}",
        'Q3': f"{q3:.2f}",
        'IQR': f"{iqr:.2f}",
        '方差': f"{var_val:.2f}",
        '标准差': f"{std_val:.2f}",
        '变异系数%': f"{cv_val:.2f}"
    })
    print(f"{col}: 极差={range_val:.2f}, IQR={iqr:.2f}, 标准差={std_val:.2f}")

dispersion_df = pd.DataFrame(dispersion)

# 3. 箱线图可视化（去除异常点）
print("\n3. 生成箱线图...")

col_names_cn = ['击杀数', '伤害量', '生存时间(秒)', '步行距离(米)', '驾驶距离(米)', '排名']

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('关键指标箱线图（不含异常点）', fontsize=16)

for i, col in enumerate(num_cols):
    ax = axes[i // 3, i % 3]
    sns.boxplot(data=agg_df[col], ax=ax, showfliers=False, color='steelblue')
    ax.set_title(col_names_cn[i])
    ax.set_ylabel('数值')

plt.tight_layout()
plt.savefig(os.path.join(plots_path, 'boxplot_all.png'), dpi=150, bbox_inches='tight')
plt.close()

# 4. 击杀数分布曲线图（KDE）
print("4. 生成击杀数分布曲线图...")

fig, ax = plt.subplots(figsize=(10, 6))
# 使用截断到15的数据绘制KDE
kills_cut = agg_df[agg_df['player_kills'] <= 15]['player_kills']
sns.kdeplot(data=kills_cut, ax=ax, bw_method=0.3, fill=True, color='steelblue', alpha=0.5)
ax.set_title('玩家击杀数分布（KDE曲线）')
ax.set_xlabel('击杀数')
ax.set_ylabel('密度')
ax.set_xlim(-1, 15)
plt.tight_layout()
plt.savefig(os.path.join(plots_path, 'boxplot_kills.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5. 直方图分布（截断极端值）
print("5. 生成直方图...")

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('关键指标分布直方图（截断99%分位）', fontsize=16)

for i, col in enumerate(num_cols):
    ax = axes[i // 3, i % 3]
    q99 = agg_df[col].quantile(0.99)
    data_cut = agg_df[agg_df[col] <= q99][col]
    data_cut.hist(bins=50, ax=ax, edgecolor='black', color='steelblue')
    ax.set_title(col_names_cn[i])
    ax.set_xlabel('数值')
    ax.set_ylabel('频次')

plt.tight_layout()
plt.savefig(os.path.join(plots_path, 'histogram_all.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5. 玩家类型识别
print("\n5. 玩家类型识别:")

# 战神：击杀数>10
killers = agg_df[agg_df['player_kills'] > 10]
print(f"战神玩家（击杀>10）: {len(killers)}人 ({len(killers)/len(agg_df)*100:.2f}%)")

# 伏地魔：生存时间>1800秒（30分钟）且伤害<100
campers = agg_df[(agg_df['player_survive_time'] > 1800) & (agg_df['player_dmg'] < 100)]
print(f"伏地魔玩家（生存>30min且伤害<100）: {len(campers)}人 ({len(campers)/len(agg_df)*100:.2f}%)")

# 普通玩家
normal = agg_df[(agg_df['player_kills'] <= 10) & 
                ~((agg_df['player_survive_time'] > 1800) & (agg_df['player_dmg'] < 100))]
print(f"普通玩家: {len(normal)}人 ({len(normal)/len(agg_df)*100:.2f}%)")

# 吃鸡玩家
winners = agg_df[agg_df['team_placement'] == 1]
print(f"吃鸡玩家: {len(winners)}人 ({len(winners)/len(agg_df)*100:.2f}%)")

# 6. 玩家类型分布饼图
print("\n6. 生成玩家类型分布图...")

labels = ['战神', '伏地魔', '普通玩家']
sizes = [len(killers), len(campers), len(normal)]
colors = ['#ff9999', '#66b3ff', '#99ff99']

fig, ax = plt.subplots(figsize=(8, 6))
ax.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
ax.set_title('玩家类型分布')
plt.savefig(os.path.join(plots_path, 'player_types_pie.png'), dpi=150, bbox_inches='tight')
plt.close()

# 7. 不同队伍规模的统计
print("\n7. 不同队伍规模统计:")
party_stats = agg_df.groupby('party_size').agg({
    'player_kills': ['mean', 'median'],
    'player_dmg': ['mean', 'median'],
    'player_survive_time': ['mean', 'median'],
    'team_placement': 'mean'
}).round(2)

print(party_stats)

# 8. 保存统计报告
report = f"""# 描述性统计分析报告

## 1. 中心趋势度量
{stats_df.to_markdown(index=False)}

## 2. 离散程度分析
{dispersion_df.to_markdown(index=False)}

## 3. 玩家类型识别
| 玩家类型 | 数量 | 比例 |
|----------|------|------|
| 战神（击杀>10） | {len(killers)} | {len(killers)/len(agg_df)*100:.2f}% |
| 伏地魔（生存>30min且伤害<100） | {len(campers)} | {len(campers)/len(agg_df)*100:.2f}% |
| 普通玩家 | {len(normal)} | {len(normal)/len(agg_df)*100:.2f}% |
| 吃鸡玩家 | {len(winners)} | {len(winners)/len(agg_df)*100:.2f}% |

## 4. 不同队伍规模统计
{party_stats.to_markdown()}

## 5. 关键发现
1. **击杀分布**: 平均击杀数为{agg_df['player_kills'].mean():.2f}，中位数为{agg_df['player_kills'].median():.0f}，说明大部分玩家击杀数较少
2. **生存时间**: 平均生存时间为{agg_df['player_survive_time'].mean():.0f}秒（约{agg_df['player_survive_time'].mean()/60:.1f}分钟）
3. **战神比例**: 仅{len(killers)/len(agg_df)*100:.2f}%的玩家击杀数超过10
4. **伏地魔比例**: {len(campers)/len(agg_df)*100:.2f}%的玩家选择"苟活"策略

## 6. 输出图表
- boxplot_all.png: 关键指标箱线图（去除异常点）
- boxplot_kills.png: 击杀数KDE分布曲线图
- histogram_all.png: 关键指标分布直方图（截断99%分位）
- player_types_pie.png: 玩家类型分布饼图
"""

with open(os.path.join(output_path, 'reports', '2_descriptive_stats_report.md'), 'w', encoding='utf-8') as f:
    f.write(report)

print("\n阶段2完成！")
