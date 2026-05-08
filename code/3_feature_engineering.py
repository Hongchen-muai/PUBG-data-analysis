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
print("阶段3：特征工程与关联研究")
print("=" * 50)

# 1. 特征衍生
print("\n1. 特征衍生:")

# 总行进距离
agg_df['total_dist'] = agg_df['player_dist_walk'] + agg_df['player_dist_ride']
print(f"总行进距离: 均值={agg_df['total_dist'].mean():.2f}米")

# 是否吃鸡
agg_df['is_win'] = (agg_df['team_placement'] == 1).astype(int)
print(f"吃鸡比例: {agg_df['is_win'].mean()*100:.2f}%")

# 伤害效率（伤害/击杀，避免除0）
agg_df['dmg_per_kill'] = np.where(agg_df['player_kills'] > 0, 
                                   agg_df['player_dmg'] / agg_df['player_kills'], 
                                   0)
print(f"伤害效率: 均值={agg_df['dmg_per_kill'].mean():.2f}")

# 生存时间（分钟）
agg_df['survive_min'] = agg_df['player_survive_time'] / 60

# 2. 相关性分析
print("\n2. 相关性分析:")

# 选择相关性分析的列
corr_cols = ['player_kills', 'player_dmg', 'player_survive_time', 
             'total_dist', 'team_placement', 'is_win']

# 计算Spearman相关系数
corr_matrix = agg_df[corr_cols].corr(method='spearman')
print("Spearman相关系数矩阵:")
print(corr_matrix.round(3))

# 3. 相关性热力图
print("\n3. 生成相关性热力图...")

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', 
            center=0, ax=ax, square=True)
ax.set_title('Spearman相关系数矩阵')
plt.tight_layout()
plt.savefig(os.path.join(plots_path, 'correlation_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()

# 4. 武器分析（deaths数据）
print("\n4. 武器分析:")

# 统计各武器击杀数
weapon_kills = death_df['killed_by'].value_counts().head(20)
print("Top20武器击杀数:")
print(weapon_kills)

# 武器击杀分布柱状图
fig, ax = plt.subplots(figsize=(12, 6))
weapon_kills.plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
ax.set_title('Top20武器击杀数分布')
ax.set_xlabel('武器名称')
ax.set_ylabel('击杀数')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(plots_path, 'weapon_kills_bar.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5. 武器与吃鸡排名关系
print("\n5. 武器与吃鸡排名关系:")

# 计算使用各武器的击杀者的平均排名
weapon_rank = death_df.groupby('killed_by')['killer_placement'].agg(['mean', 'count']).head(20)
weapon_rank = weapon_rank[weapon_rank['count'] >= 100]  # 过滤样本太少的武器
weapon_rank = weapon_rank.sort_values('mean')
print("武器与击杀者平均排名:")
print(weapon_rank.round(2))

# 6. 不同地图的武器偏好
print("\n6. 不同地图的武器偏好:")

# 获取地图列表
maps = death_df['map'].unique()
print(f"地图: {maps}")

# 每个地图的Top5武器
for m in maps:
    if pd.isna(m):
        continue
    map_weapons = death_df[death_df['map'] == m]['killed_by'].value_counts().head(5)
    print(f"\n{m} Top5武器:")
    print(map_weapons)

# 7. 距离分析
print("\n7. 击杀距离分析:")

# 计算击杀距离（UE坐标÷100转换为米）
death_df['dist'] = np.sqrt(
    (death_df['killer_position_x'] - death_df['victim_position_x'])**2 +
    (death_df['killer_position_y'] - death_df['victim_position_y'])**2
) / 100  # UE坐标单位转换为米

print(f"击杀距离: 均值={death_df['dist'].mean():.2f}米, 中位数={death_df['dist'].median():.2f}米")

# 距离分布直方图
fig, ax = plt.subplots(figsize=(10, 6))
q99_dist = death_df['dist'].quantile(0.99)
death_df[death_df['dist'] <= q99_dist]['dist'].hist(bins=100, ax=ax, edgecolor='black', color='steelblue')
ax.set_title('击杀距离分布')
ax.set_xlabel('距离（米）')
ax.set_ylabel('频次')
ax.axvline(x=death_df['dist'].median(), color='r', linestyle='--', label=f'中位数: {death_df["dist"].median():.1f}米')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(plots_path, 'kill_distance_hist.png'), dpi=150, bbox_inches='tight')
plt.close()

# 8. 不同武器的有效射程
print("\n8. 不同武器的有效射程:")

# 选择常见武器
common_weapons = ['M416', 'SCAR-L', 'AKM', 'M16A4', 'Kar98k', 'AWM', 'UMP9', 'S686']
weapon_dist = death_df[death_df['killed_by'].isin(common_weapons)].groupby('killed_by')['dist'].agg(['mean', 'median', 'count'])
weapon_dist = weapon_dist.sort_values('mean', ascending=False)
print("不同武器的平均击杀距离:")
print(weapon_dist.round(2))

# 武器射程箱线图（去除异常值，异常值单独记录）
weapon_data = death_df[death_df['killed_by'].isin(common_weapons)][['killed_by', 'dist']]

# 使用IQR方法识别异常值并保存
outlier_list = []
for w in common_weapons:
    w_data = weapon_data[weapon_data['killed_by'] == w]['dist']
    q1 = w_data.quantile(0.25)
    q3 = w_data.quantile(0.75)
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    outliers = w_data[w_data > upper]
    for val in outliers:
        outlier_list.append({'weapon': w, 'dist_m': round(val, 2)})

outlier_df = pd.DataFrame(outlier_list)
outlier_df.to_csv(os.path.join(output_path, 'weapon_distance_outliers.csv'), index=False, encoding='utf-8-sig')
print(f"\n武器距离异常值已保存: {len(outlier_df)}条")

# 绘制箱线图（不显示异常点）
fig, ax = plt.subplots(figsize=(12, 6))
sns.boxplot(data=weapon_data, x='killed_by', y='dist', ax=ax, showfliers=False, 
            order=common_weapons)
ax.set_title('不同武器的击杀距离分布（不含异常点）')
ax.set_xlabel('武器')
ax.set_ylabel('距离（米）')
ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(plots_path, 'weapon_distance_boxplot.png'), dpi=150, bbox_inches='tight')
plt.close()

# 9. 热力图：击杀数vs排名、生存时间vs排名
print("\n9. 生成热力图...")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 击杀数vs排名热力图
h1 = axes[0].hist2d(agg_df['player_kills'], agg_df['team_placement'], 
                    bins=[range(0, 16, 1), range(1, 102, 2)], cmap='YlOrRd', cmin=1)
plt.colorbar(h1[3], ax=axes[0], label='玩家数')
axes[0].set_xlabel('击杀数')
axes[0].set_ylabel('排名（1=吃鸡）')
axes[0].set_title('击杀数与排名关系')

# 生存时间vs排名热力图
h2 = axes[1].hist2d(agg_df['player_survive_time']/60, agg_df['team_placement'], 
                    bins=[50, 50], cmap='YlOrRd', cmin=1)
plt.colorbar(h2[3], ax=axes[1], label='玩家数')
axes[1].set_xlabel('生存时间（分钟）')
axes[1].set_ylabel('排名（1=吃鸡）')
axes[1].set_title('生存时间与排名关系')

plt.tight_layout()
plt.savefig(os.path.join(plots_path, 'kills_rank_scatter.png'), dpi=150, bbox_inches='tight')
plt.close()

# 10. 保存特征工程报告
report = f"""# 特征工程与关联研究报告

## 1. 特征衍生
| 特征 | 均值 | 说明 |
|------|------|------|
| 总行进距离 | {agg_df['total_dist'].mean():.2f}米 | 步行+驾驶 |
| 吃鸡比例 | {agg_df['is_win'].mean()*100:.2f}% | team_placement=1 |
| 伤害效率 | {agg_df['dmg_per_kill'].mean():.2f} | 伤害/击杀 |

## 2. 相关性分析（Spearman）
{corr_matrix.round(3).to_markdown()}

### 关键发现
1. **击杀数与排名**: 相关系数={corr_matrix.loc['player_kills', 'team_placement']:.3f}，负相关，击杀越多排名越靠前
2. **生存时间与排名**: 相关系数={corr_matrix.loc['player_survive_time', 'team_placement']:.3f}，负相关，生存越久排名越靠前
3. **移动距离与排名**: 相关系数={corr_matrix.loc['total_dist', 'team_placement']:.3f}，负相关

## 3. 武器分析
### Top10武器击杀数
{weapon_kills.head(10).to_markdown()}

### 不同武器的平均击杀距离
{weapon_dist.to_markdown()}

## 4. 距离分析
- 平均击杀距离: {death_df['dist'].mean():.2f}米
- 中位击杀距离: {death_df['dist'].median():.2f}米

## 5. 关键结论
1. **杀人确实更容易吃鸡**: 击杀数与排名呈负相关（击杀越多，排名数字越小，即越靠前）
2. **生存时间很重要**: 生存时间与排名也呈负相关
3. **武器选择**: M416、SCAR-L等突击步枪是主流武器
4. **距离策略**: 大部分击杀发生在近距离，狙击枪适合远距离作战

## 6. 输出图表
- correlation_heatmap.png: 相关性热力图
- weapon_kills_bar.png: 武器击杀数柱状图
- kill_distance_hist.png: 击杀距离分布
- weapon_distance_boxplot.png: 武器射程箱线图（不含异常点）
- kills_rank_scatter.png: 击杀数/生存时间与排名热力图
- weapon_distance_outliers.csv: 武器距离异常值记录
"""

with open(os.path.join(output_path, 'reports', '3_feature_engineering_report.md'), 'w', encoding='utf-8') as f:
    f.write(report)

print("\n阶段3完成！")
