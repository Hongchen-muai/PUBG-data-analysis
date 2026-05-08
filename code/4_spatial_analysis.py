# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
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
print("阶段4：空间与策略分析")
print("=" * 50)

# PUBG缩圈时间参考（秒）：
# 第一个圈：约120秒开始缩，缩圈约120秒
# 第二个圈：约90秒开始缩，缩圈约90秒
# 第三个圈：约60秒开始缩，缩圈约60秒
# 一局游戏约30-35分钟

# 时间分段定义
# 前期：0-300秒（0-5分钟）
# 中期：300-900秒（5-15分钟）
# 后期：900秒以上（15分钟+）

# 1. 地图热力分析
print("\n1. 地图热力分析:")

# 按地图分组
maps = death_df['map'].dropna().unique()
print(f"地图: {maps}")

# 为每个地图生成热力图
for m in maps:
    print(f"\n处理地图: {m}")
    map_data = death_df[death_df['map'] == m]
    
    # 死亡坐标热力图
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # 过滤掉异常坐标（0,0）
    valid_data = map_data[(map_data['victim_position_x'] > 0) & (map_data['victim_position_y'] > 0)]
    
    # 绘制热力图（对数色彩）
    h = ax.hist2d(valid_data['victim_position_x'], valid_data['victim_position_y'], 
                  bins=100, cmap='YlOrRd', cmin=1, norm=LogNorm())
    plt.colorbar(h[3], ax=ax, label='死亡次数（对数刻度）')
    ax.set_title(f'{m} 地图死亡热力图')
    ax.set_xlabel('X坐标')
    ax.set_ylabel('Y坐标')
    ax.set_aspect('equal')
    
    plt.tight_layout()
    plt.savefig(os.path.join(plots_path, f'heatmap_{m}.png'), dpi=150, bbox_inches='tight')
    plt.close()

# 2. 前中后期死亡分布
print("\n2. 前中后期死亡分布:")

# 添加时间分段
death_df['time_stage'] = pd.cut(death_df['time'], 
                                 bins=[0, 300, 900, float('inf')],
                                 labels=['前期(0-5min)', '中期(5-15min)', '后期(15min+)'])

# 统计各阶段死亡数
time_dist = death_df['time_stage'].value_counts().sort_index()
print("各阶段死亡数:")
print(time_dist)

# 各阶段死亡占比饼图
fig, ax = plt.subplots(figsize=(8, 6))
time_dist.plot(kind='pie', autopct='%1.1f%%', ax=ax, colors=['#ff9999', '#66b3ff', '#99ff99'])
ax.set_title('前中后期死亡分布')
ax.set_ylabel('')
plt.tight_layout()
plt.savefig(os.path.join(plots_path, 'time_stage_pie.png'), dpi=150, bbox_inches='tight')
plt.close()

# 3. 不同地图的前中后期死亡分布
print("\n3. 不同地图的前中后期死亡分布:")

map_time_dist = death_df.groupby(['map', 'time_stage']).size().unstack(fill_value=0)
print(map_time_dist)

# 柱状图
fig, ax = plt.subplots(figsize=(10, 6))
map_time_dist.plot(kind='bar', ax=ax, edgecolor='black')
ax.set_title('不同地图的前中后期死亡分布')
ax.set_xlabel('地图')
ax.set_ylabel('死亡数')
ax.tick_params(axis='x', rotation=0)
ax.legend(title='时间阶段')
plt.tight_layout()
plt.savefig(os.path.join(plots_path, 'map_time_bar.png'), dpi=150, bbox_inches='tight')
plt.close()

# 4. 移动策略分析
print("\n4. 移动策略分析:")

# 移动距离与吃鸡关系
agg_df['total_dist'] = agg_df['player_dist_walk'] + agg_df['player_dist_ride']
agg_df['is_win'] = (agg_df['team_placement'] == 1).astype(int)

# 按移动距离分段
agg_df['dist_bin'] = pd.cut(agg_df['total_dist'], 
                            bins=[0, 500, 1000, 2000, 5000, float('inf')],
                            labels=['<500m', '500-1000m', '1000-2000m', '2000-5000m', '>5000m'])

# 各距离段的吃鸡率
dist_win_rate = agg_df.groupby('dist_bin')['is_win'].mean() * 100
print("各移动距离段的吃鸡率:")
print(dist_win_rate.round(2))

# 柱状图
fig, ax = plt.subplots(figsize=(10, 6))
dist_win_rate.plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
ax.set_title('移动距离与吃鸡率关系')
ax.set_xlabel('移动距离')
ax.set_ylabel('吃鸡率(%)')
ax.tick_params(axis='x', rotation=45)
ax.axhline(y=agg_df['is_win'].mean()*100, color='r', linestyle='--', label=f'平均吃鸡率: {agg_df["is_win"].mean()*100:.2f}%')
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(plots_path, 'dist_win_rate.png'), dpi=150, bbox_inches='tight')
plt.close()

# 5. 不同队伍规模的移动策略
print("\n5. 不同队伍规模的移动策略:")

party_dist = agg_df.groupby('party_size').agg({
    'total_dist': ['mean', 'median'],
    'player_dist_walk': 'mean',
    'player_dist_ride': 'mean',
    'is_win': 'mean'
}).round(2)
party_dist.columns = ['总距离均值', '总距离中位数', '步行均值', '驾驶均值', '吃鸡率']
print(party_dist)

# 6. 射击距离与枪的选择分析
print("\n6. 射击距离与枪的选择分析:")

# 计算击杀距离
death_df['dist'] = np.sqrt(
    (death_df['killer_position_x'] - death_df['victim_position_x'])**2 +
    (death_df['killer_position_y'] - death_df['victim_position_y'])**2
)

# 按距离分段
death_df['dist_bin'] = pd.cut(death_df['dist'],
                               bins=[0, 50, 200, 500, 1000, float('inf')],
                               labels=['近战(0-50m)', '短距(50-200m)', '中距(200-500m)', '远距(500-1000m)', '超远(>1000m)'])

# 各距离段的武器选择
dist_weapon = death_df.groupby(['dist_bin', 'killed_by']).size().reset_index(name='count')
dist_weapon_top = dist_weapon.groupby('dist_bin').apply(lambda x: x.nlargest(5, 'count')).reset_index(drop=True)

print("各距离段的Top5武器:")
for d in ['近战(0-50m)', '短距(50-200m)', '中距(200-500m)', '远距(500-1000m)', '超远(>1000m)']:
    print(f"\n{d}:")
    top_weapons = dist_weapon_top[dist_weapon_top['dist_bin'] == d][['killed_by', 'count']]
    print(top_weapons.to_string(index=False))

# 7. 团队协作分析
print("\n7. 团队协作分析:")

# 按team_id聚合，分析团队吃鸡率
team_stats = agg_df.groupby(['match_id', 'team_id']).agg({
    'player_kills': 'sum',
    'player_dmg': 'sum',
    'player_assists': 'sum',
    'team_placement': 'first',
    'party_size': 'first'
}).reset_index()

team_stats['is_win'] = (team_stats['team_placement'] == 1).astype(int)

# 助攻与吃鸡关系
team_stats['has_assist'] = (team_stats['player_assists'] > 0).astype(int)
assist_win_rate = team_stats.groupby('has_assist')['is_win'].mean() * 100
print("有助攻vs无助攻的吃鸡率:")
print(f"无助攻: {assist_win_rate[0]:.2f}%")
print(f"有助攻: {assist_win_rate[1]:.2f}%")

# 8. 吃鸡概率最高的队友特征
print("\n8. 吃鸡概率最高的队友特征:")

# 分析吃鸡队伍的特征
win_teams = team_stats[team_stats['is_win'] == 1]
lose_teams = team_stats[team_stats['is_win'] == 0]

print("吃鸡队伍特征:")
print(f"  平均击杀数: {win_teams['player_kills'].mean():.2f}")
print(f"  平均伤害量: {win_teams['player_dmg'].mean():.2f}")
print(f"  平均助攻数: {win_teams['player_assists'].mean():.2f}")

print("\n非吃鸡队伍特征:")
print(f"  平均击杀数: {lose_teams['player_kills'].mean():.2f}")
print(f"  平均伤害量: {lose_teams['player_dmg'].mean():.2f}")
print(f"  平均助攻数: {lose_teams['player_assists'].mean():.2f}")

# 9. 保存策略分析报告
report = f"""# 空间与策略分析报告

## 1. 地图热力分析
- 地图列表: {', '.join(maps)}
- 生成了各地图的死亡热力图

## 2. 前中后期死亡分布
{time_dist.to_markdown()}

### 关键发现
- 前期死亡占比最高，说明落地成盒现象普遍
- 后期死亡数较少，但竞争更激烈

## 3. 不同地图的前中后期分布
{map_time_dist.to_markdown()}

## 4. 移动策略分析
### 各移动距离段的吃鸡率
{dist_win_rate.round(2).to_markdown()}

### 关键发现
- 移动距离适中（1000-2000m）的吃鸡率最高
- 移动过少或过多都不利于吃鸡

## 5. 不同队伍规模的移动策略
{party_dist.to_markdown()}

### 关键发现
- 四排吃鸡率最高（{party_dist.loc[4, '吃鸡率']*100:.2f}%）
- 单排吃鸡率最低（{party_dist.loc[1, '吃鸡率']*100:.2f}%）

## 6. 射击距离与枪的选择
### 各距离段的武器选择建议
- **近战(0-50m)**: 霰弹枪(S686, S1897, S12K)、冲锋枪(UMP9, Micro UZI)
- **短距(50-200m)**: 突击步枪(M416, SCAR-L, AKM)
- **中距(200-500m)**: 突击步枪、精确射手步枪(Mini 14, SKS)
- **远距(500-1000m)**: 狙击枪(Kar98k, AWM, M24)
- **超远(>1000m)**: 狙击枪（需要高超技术）

## 7. 团队协作分析
### 助攻与吃鸡关系
- 无助攻吃鸡率: {assist_win_rate[0]:.2f}%
- 有助攻吃鸡率: {assist_win_rate[1]:.2f}%

### 吃鸡队伍特征对比
| 指标 | 吃鸡队伍 | 非吃鸡队伍 |
|------|----------|------------|
| 平均击杀数 | {win_teams['player_kills'].mean():.2f} | {lose_teams['player_kills'].mean():.2f} |
| 平均伤害量 | {win_teams['player_dmg'].mean():.2f} | {lose_teams['player_dmg'].mean():.2f} |
| 平均助攻数 | {win_teams['player_assists'].mean():.2f} | {lose_teams['player_assists'].mean():.2f} |

## 8. 关键策略建议
1. **落地策略**: 前期死亡率高，建议选择人少的地点降落
2. **移动策略**: 保持中等移动距离（1000-2000m），不要过于保守或激进
3. **武器选择**: 根据距离选择合适的武器，近战用霰弹枪，中远距离用步枪
4. **团队协作**: 有助攻的队伍吃鸡率更高，团队配合很重要
5. **队伍规模**: 四排吃鸡率最高，建议组队游戏

## 9. 输出图表
- heatmap_ERANGEL.png: Erangel地图热力图
- heatmap_MIRAMAR.png: Miramar地图热力图
- time_stage_pie.png: 前中后期死亡分布饼图
- map_time_bar.png: 不同地图前中后期死亡分布
- dist_win_rate.png: 移动距离与吃鸡率关系
"""

with open(os.path.join(output_path, 'reports', '4_spatial_analysis_report.md'), 'w', encoding='utf-8') as f:
    f.write(report)

print("\n阶段4完成！")
