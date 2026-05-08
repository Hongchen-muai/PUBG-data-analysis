# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_path = os.path.join(base_path, 'output')

print("读取数据...")
agg_df = pd.read_csv(os.path.join(output_path, 'aggregate_clean.csv'))
death_df = pd.read_csv(os.path.join(output_path, 'deaths_clean.csv'))

# 特征衍生
agg_df['total_dist'] = agg_df['player_dist_walk'] + agg_df['player_dist_ride']
agg_df['is_win'] = (agg_df['team_placement'] == 1).astype(int)
agg_df['dmg_per_kill'] = np.where(agg_df['player_kills'] > 0, agg_df['player_dmg'] / agg_df['player_kills'], 0)
agg_df['survive_min'] = agg_df['player_survive_time'] / 60

# 击杀距离修正
death_df['dist'] = np.sqrt(
    (death_df['killer_position_x'] - death_df['victim_position_x'])**2 +
    (death_df['killer_position_y'] - death_df['victim_position_y'])**2
) / 100

print("=" * 60)
print("详细数据分析")
print("=" * 60)

# ==================== 1. 整体数据概况 ====================
print("\n" + "=" * 60)
print("一、整体数据概况")
print("=" * 60)

print(f"\n总玩家数: {len(agg_df)}")
print(f"总比赛场次: {agg_df['match_id'].nunique()}")
print(f"总击杀事件数: {len(death_df)}")
print(f"地图: {death_df['map'].dropna().unique()}")

print(f"\n--- 关键指标统计 ---")
for col in ['player_kills', 'player_dmg', 'player_survive_time', 'total_dist', 'team_placement']:
    print(f"\n{col}:")
    print(f"  均值: {agg_df[col].mean():.2f}")
    print(f"  中位数: {agg_df[col].median():.2f}")
    print(f"  标准差: {agg_df[col].std():.2f}")
    print(f"  最小值: {agg_df[col].min():.2f}")
    print(f"  最大值: {agg_df[col].max():.2f}")
    print(f"  25%分位: {agg_df[col].quantile(0.25):.2f}")
    print(f"  75%分位: {agg_df[col].quantile(0.75):.2f}")

# ==================== 2. 击杀分析 ====================
print("\n" + "=" * 60)
print("二、击杀分析")
print("=" * 60)

print("\n--- 击杀数分布 ---")
kills_dist = agg_df['player_kills'].value_counts().sort_index()
for k in range(0, 11):
    cnt = kills_dist.get(k, 0)
    print(f"  击杀{k}次: {cnt}人 ({cnt/len(agg_df)*100:.2f}%)")
cnt_gt10 = len(agg_df[agg_df['player_kills'] > 10])
print(f"  击杀>10次: {cnt_gt10}人 ({cnt_gt10/len(agg_df)*100:.2f}%)")

print("\n--- 击杀数与排名关系 ---")
for k in [0, 1, 2, 3, 5, 8, 10]:
    sub = agg_df[agg_df['player_kills'] == k] if k < 10 else agg_df[agg_df['player_kills'] >= k]
    if len(sub) > 0:
        print(f"  击杀{'=' if k < 10 else '≥'}{k}: 平均排名={sub['team_placement'].mean():.2f}, 吃鸡率={sub['is_win'].mean()*100:.2f}%, 样本数={len(sub)}")

print("\n--- 高击杀玩家特征（击杀≥5）---")
high_kills = agg_df[agg_df['player_kills'] >= 5]
low_kills = agg_df[agg_df['player_kills'] <= 1]
print(f"高击杀玩家: {len(high_kills)}人 ({len(high_kills)/len(agg_df)*100:.2f}%)")
print(f"  平均伤害: {high_kills['player_dmg'].mean():.2f}")
print(f"  平均生存时间: {high_kills['survive_min'].mean():.2f}分钟")
print(f"  平均移动距离: {high_kills['total_dist'].mean():.2f}米")
print(f"  平均排名: {high_kills['team_placement'].mean():.2f}")
print(f"  吃鸡率: {high_kills['is_win'].mean()*100:.2f}%")

print(f"\n低击杀玩家（击杀≤1）: {len(low_kills)}人 ({len(low_kills)/len(agg_df)*100:.2f}%)")
print(f"  平均伤害: {low_kills['player_dmg'].mean():.2f}")
print(f"  平均生存时间: {low_kills['survive_min'].mean():.2f}分钟")
print(f"  平均移动距离: {low_kills['total_dist'].mean():.2f}米")
print(f"  平均排名: {low_kills['team_placement'].mean():.2f}")
print(f"  吃鸡率: {low_kills['is_win'].mean()*100:.2f}%")

# ==================== 3. 武器分析 ====================
print("\n" + "=" * 60)
print("三、武器分析")
print("=" * 60)

print("\n--- 武器击杀数Top15（排除非武器）---")
exclude = ['Down and Out', 'Bluezone', 'Falling', 'Drown', 'Hit by Car']
weapon_df = death_df[~death_df['killed_by'].isin(exclude)]
weapon_kills = weapon_df['killed_by'].value_counts().head(15)
for w, cnt in weapon_kills.items():
    print(f"  {w}: {cnt}次 ({cnt/len(weapon_df)*100:.2f}%)")

print("\n--- 各武器平均击杀距离 ---")
common_weapons = ['M416', 'SCAR-L', 'AKM', 'M16A4', 'Kar98k', 'AWM', 'UMP9', 'S686', 'Mini 14', 'SKS']
weapon_dist = weapon_df[weapon_df['killed_by'].isin(common_weapons)].groupby('killed_by')['dist'].agg(['mean', 'median', 'count'])
weapon_dist = weapon_dist.sort_values('mean', ascending=False)
for w in weapon_dist.index:
    row = weapon_dist.loc[w]
    print(f"  {w}: 均值={row['mean']:.1f}米, 中位数={row['median']:.1f}米, 样本={int(row['count'])}")

print("\n--- 使用各武器的击杀者平均排名 ---")
weapon_rank = weapon_df.groupby('killed_by').agg({
    'killer_placement': 'mean',
    'killed_by': 'count'
}).rename(columns={'killed_by': 'count'})
weapon_rank = weapon_rank[weapon_rank['count'] >= 500].sort_values('killer_placement')
print("排名越小越好（1=吃鸡）:")
for w in weapon_rank.head(10).index:
    row = weapon_rank.loc[w]
    print(f"  {w}: 平均排名={row['killer_placement']:.2f}, 样本={int(row['count'])}")

print("\n--- 不同地图武器偏好 ---")
for m in ['ERANGEL', 'MIRAMAR']:
    print(f"\n{m}:")
    map_weapon = weapon_df[weapon_df['map'] == m]['killed_by'].value_counts().head(5)
    for w, cnt in map_weapon.items():
        print(f"  {w}: {cnt}次")

# ==================== 4. 距离分析 ====================
print("\n" + "=" * 60)
print("四、距离分析")
print("=" * 60)

print(f"\n--- 击杀距离统计 ---")
print(f"平均击杀距离: {death_df['dist'].mean():.2f}米")
print(f"中位击杀距离: {death_df['dist'].median():.2f}米")

print(f"\n--- 距离段分布 ---")
death_df['dist_bin'] = pd.cut(death_df['dist'], bins=[0, 10, 50, 100, 200, 500, 1000, float('inf')],
                               labels=['0-10m', '10-50m', '50-100m', '100-200m', '200-500m', '500-1000m', '>1000m'])
dist_dist = death_df['dist_bin'].value_counts().sort_index()
for d, cnt in dist_dist.items():
    print(f"  {d}: {cnt}次 ({cnt/len(death_df)*100:.2f}%)")

print(f"\n--- 距离段与武器选择 ---")
for d in ['0-10m', '10-50m', '50-100m', '100-200m', '200-500m', '500-1000m', '>1000m']:
    sub = death_df[death_df['dist_bin'] == d]
    top3 = sub[~sub['killed_by'].isin(exclude)]['killed_by'].value_counts().head(3)
    print(f"\n  {d} Top3武器:")
    for w, cnt in top3.items():
        print(f"    {w}: {cnt}次")

# ==================== 5. 移动分析 ====================
print("\n" + "=" * 60)
print("五、移动分析")
print("=" * 60)

print("\n--- 移动距离与吃鸡率 ---")
agg_df['dist_bin'] = pd.cut(agg_df['total_dist'], bins=[0, 500, 1000, 2000, 3000, 5000, float('inf')],
                            labels=['<500m', '500-1000m', '1000-2000m', '2000-3000m', '3000-5000m', '>5000m'])
for d in ['<500m', '500-1000m', '1000-2000m', '2000-3000m', '3000-5000m', '>5000m']:
    sub = agg_df[agg_df['dist_bin'] == d]
    if len(sub) > 0:
        print(f"  {d}: 吃鸡率={sub['is_win'].mean()*100:.2f}%, 平均排名={sub['team_placement'].mean():.2f}, 样本={len(sub)}")

print("\n--- 步行vs驾驶 ---")
agg_df['walk_ratio'] = np.where(agg_df['total_dist'] > 0, agg_df['player_dist_walk'] / agg_df['total_dist'], 0)
agg_df['walk_bin'] = pd.cut(agg_df['walk_ratio'], bins=[0, 0.5, 0.8, 1.0], labels=['驾驶为主', '混合', '步行为主'])
for d in ['驾驶为主', '混合', '步行为主']:
    sub = agg_df[agg_df['walk_bin'] == d]
    if len(sub) > 0:
        print(f"  {d}: 吃鸡率={sub['is_win'].mean()*100:.2f}%, 平均排名={sub['team_placement'].mean():.2f}, 样本={len(sub)}")

# ==================== 6. 队伍规模分析 ====================
print("\n" + "=" * 60)
print("六、队伍规模分析（单排/双排/四排）")
print("=" * 60)

for ps in [1, 2, 4]:
    sub = agg_df[agg_df['party_size'] == ps]
    mode_name = {1: '单排', 2: '双排', 4: '四排'}[ps]
    print(f"\n--- {mode_name}（样本: {len(sub)}人）---")
    print(f"  吃鸡率: {sub['is_win'].mean()*100:.2f}%")
    print(f"  平均排名: {sub['team_placement'].mean():.2f}")
    print(f"  平均击杀: {sub['player_kills'].mean():.2f}")
    print(f"  平均伤害: {sub['player_dmg'].mean():.2f}")
    print(f"  平均生存时间: {sub['survive_min'].mean():.2f}分钟")
    print(f"  平均移动距离: {sub['total_dist'].mean():.2f}米")
    print(f"  平均助攻: {sub['player_assists'].mean():.2f}")
    print(f"  平均击倒: {sub['player_dbno'].mean():.2f}")
    
    # 高击杀玩家比例
    high_k = len(sub[sub['player_kills'] >= 5]) / len(sub) * 100
    print(f"  高击杀(≥5)比例: {high_k:.2f}%")
    
    # 击杀数与吃鸡率
    for k in [0, 1, 2, 3, 5]:
        ksub = sub[sub['player_kills'] == k] if k < 5 else sub[sub['player_kills'] >= k]
        if len(ksub) > 0:
            print(f"    击杀{'=' if k < 5 else '≥'}{k}: 吃鸡率={ksub['is_win'].mean()*100:.2f}%, 样本={len(ksub)}")

# ==================== 7. 生存时间分析 ====================
print("\n" + "=" * 60)
print("七、生存时间分析")
print("=" * 60)

agg_df['time_bin'] = pd.cut(agg_df['survive_min'], bins=[0, 3, 5, 10, 15, 20, 30, float('inf')],
                            labels=['0-3min', '3-5min', '5-10min', '10-15min', '15-20min', '20-30min', '>30min'])
for t in ['0-3min', '3-5min', '5-10min', '10-15min', '15-20min', '20-30min', '>30min']:
    sub = agg_df[agg_df['time_bin'] == t]
    if len(sub) > 0:
        print(f"  {t}: 吃鸡率={sub['is_win'].mean()*100:.2f}%, 平均排名={sub['team_placement'].mean():.2f}, 平均击杀={sub['player_kills'].mean():.2f}, 样本={len(sub)}")

# ==================== 8. 团队协作分析 ====================
print("\n" + "=" * 60)
print("八、团队协作分析")
print("=" * 60)

print("\n--- 助攻与吃鸡关系 ---")
agg_df['has_assist'] = (agg_df['player_assists'] > 0).astype(int)
for a in [0, 1]:
    sub = agg_df[agg_df['has_assist'] == a]
    label = '无助攻' if a == 0 else '有助攻'
    print(f"  {label}: 吃鸡率={sub['is_win'].mean()*100:.2f}%, 平均排名={sub['team_placement'].mean():.2f}, 样本={len(sub)}")

print("\n--- 击倒与吃鸡关系 ---")
agg_df['has_dbno'] = (agg_df['player_dbno'] > 0).astype(int)
for d in [0, 1]:
    sub = agg_df[agg_df['has_dbno'] == d]
    label = '无击倒' if d == 0 else '有击倒'
    print(f"  {label}: 吃鸡率={sub['is_win'].mean()*100:.2f}%, 平均排名={sub['team_placement'].mean():.2f}, 样本={len(sub)}")

# ==================== 9. 吃鸡队伍特征 ====================
print("\n" + "=" * 60)
print("九、吃鸡队伍特征分析")
print("=" * 60)

# 按队伍聚合
team_df = agg_df.groupby(['match_id', 'team_id']).agg({
    'player_kills': 'sum',
    'player_dmg': 'sum',
    'player_assists': 'sum',
    'player_dbno': 'sum',
    'total_dist': 'mean',
    'team_placement': 'first',
    'party_size': 'first',
    'player_survive_time': 'mean'
}).reset_index()
team_df['is_win'] = (team_df['team_placement'] == 1).astype(int)

win_team = team_df[team_df['is_win'] == 1]
lose_team = team_df[team_df['is_win'] == 0]

print("\n--- 吃鸡队伍 vs 非吃鸡队伍 ---")
for col in ['player_kills', 'player_dmg', 'player_assists', 'player_dbno', 'total_dist', 'player_survive_time']:
    print(f"\n{col}:")
    print(f"  吃鸡队伍: 均值={win_team[col].mean():.2f}, 中位数={win_team[col].median():.2f}")
    print(f"  非吃鸡队伍: 均值={lose_team[col].mean():.2f}, 中位数={lose_team[col].median():.2f}")

# ==================== 10. 时间节奏分析 ====================
print("\n" + "=" * 60)
print("十、时间节奏分析")
print("=" * 60)

print("\n--- 前中后期死亡分布 ---")
death_df['time_stage'] = pd.cut(death_df['time'], bins=[0, 300, 900, float('inf')],
                                labels=['前期(0-5min)', '中期(5-15min)', '后期(15min+)'])
time_dist = death_df['time_stage'].value_counts().sort_index()
for t, cnt in time_dist.items():
    print(f"  {t}: {cnt}次 ({cnt/len(death_df)*100:.2f}%)")

print("\n--- 前中后期武器偏好 ---")
for t in ['前期(0-5min)', '中期(5-15min)', '后期(15min+)']:
    sub = death_df[death_df['time_stage'] == t]
    top3 = sub[~sub['killed_by'].isin(exclude)]['killed_by'].value_counts().head(3)
    print(f"\n  {t} Top3武器:")
    for w, cnt in top3.items():
        print(f"    {w}: {cnt}次")

# ==================== 11. 综合分析与推荐 ====================
print("\n" + "=" * 60)
print("十一、综合分析与最佳方案推荐")
print("=" * 60)

print("""
=== 科学吃鸡最佳方案推荐 ===

【武器选择推荐】
1. 主武器: M416（最全能，中近距离首选）
2. 副武器: Kar98k/AWM（远距离一击必杀）或 S686（近战爆发）
3. 备选: SCAR-L（稳定性好）、AKM（伤害高）

【移动策略推荐】
1. 最佳移动距离: 2000-3000米（吃鸡率最高区间）
2. 前期: 快速落地搜集装备，移动距离控制在500米内
3. 中期: 根据毒圈转移，移动距离1000-2000米
4. 后期: 卡点为主，减少不必要移动

【战斗策略推荐】
1. 近距离(0-50m): 霰弹枪 > 冲锋枪 > 步枪
2. 中距离(50-200m): 突击步枪（M416/SCAR-L）
3. 远距离(200m+): 狙击枪（Kar98k/AWM）
4. 选择有利地形: 高打低，有掩体

【团队协作推荐】
1. 四排吃鸡率最高（4%），建议组队游戏
2. 助攻很重要：有助攻队伍吃鸡率是无助攻的6.5倍
3. 分工明确：突击手、狙击手、支援手

【时间节奏推荐】
1. 前期(0-5min): 避免落地成盒，死亡率31%
2. 中期(5-15min): 选择性交战，积累装备
3. 后期(15min+): 卡点为主，决赛圈一击制胜
""")

# ==================== 12. 保存详细报告 ====================
print("\n保存详细分析报告...")

report = f"""# 详细数据分析报告

## 一、整体数据概况
- 总玩家数: {len(agg_df)}
- 总比赛场次: {agg_df['match_id'].nunique()}
- 总击杀事件数: {len(death_df)}
- 地图: {', '.join(death_df['map'].dropna().unique())}

## 二、击杀分析

### 击杀数分布
| 击杀数 | 人数 | 比例 |
|--------|------|------|
"""

for k in range(0, 11):
    cnt = len(agg_df[agg_df['player_kills'] == k])
    report += f"| {k} | {cnt} | {cnt/len(agg_df)*100:.2f}% |\n"

cnt_gt10 = len(agg_df[agg_df['player_kills'] > 10])
report += f"| >10 | {cnt_gt10} | {cnt_gt10/len(agg_df)*100:.2f}% |\n"

report += """
### 击杀数与排名关系
| 击杀数 | 平均排名 | 吃鸡率 |
|--------|----------|--------|
"""

for k in [0, 1, 2, 3, 5, 8, 10]:
    sub = agg_df[agg_df['player_kills'] == k] if k < 10 else agg_df[agg_df['player_kills'] >= k]
    if len(sub) > 0:
        report += f"| {'=' if k < 10 else '≥'}{k} | {sub['team_placement'].mean():.2f} | {sub['is_win'].mean()*100:.2f}% |\n"

report += """
## 三、武器分析

### 武器击杀数Top10
| 武器 | 击杀数 | 比例 |
|------|--------|------|
"""

weapon_kills_top10 = weapon_df['killed_by'].value_counts().head(10)
for w, cnt in weapon_kills_top10.items():
    report += f"| {w} | {cnt} | {cnt/len(weapon_df)*100:.2f}% |\n"

report += """
### 各武器平均击杀距离
| 武器 | 均值(米) | 中位数(米) | 样本数 |
|------|----------|------------|--------|
"""

for w in weapon_dist.index:
    row = weapon_dist.loc[w]
    report += f"| {w} | {row['mean']:.1f} | {row['median']:.1f} | {int(row['count'])} |\n"

report += """
## 四、距离分析

### 击杀距离分布
| 距离段 | 击杀数 | 比例 |
|--------|--------|------|
"""

for d, cnt in dist_dist.items():
    report += f"| {d} | {cnt} | {cnt/len(death_df)*100:.2f}% |\n"

report += """
## 五、移动分析

### 移动距离与吃鸡率
| 移动距离 | 吃鸡率 | 平均排名 | 样本数 |
|----------|--------|----------|--------|
"""

for d in ['<500m', '500-1000m', '1000-2000m', '2000-3000m', '3000-5000m', '>5000m']:
    sub = agg_df[agg_df['dist_bin'] == d]
    if len(sub) > 0:
        report += f"| {d} | {sub['is_win'].mean()*100:.2f}% | {sub['team_placement'].mean():.2f} | {len(sub)} |\n"

report += """
## 六、队伍规模分析

### 单排/双排/四排对比
| 指标 | 单排 | 双排 | 四排 |
|------|------|------|------|
"""

for col, name in [('is_win', '吃鸡率'), ('team_placement', '平均排名'), ('player_kills', '平均击杀'), 
                   ('player_dmg', '平均伤害'), ('survive_min', '平均生存时间(分钟)'), ('total_dist', '平均移动距离(米)')]:
    vals = []
    for ps in [1, 2, 4]:
        sub = agg_df[agg_df['party_size'] == ps]
        if col == 'is_win':
            vals.append(f"{sub[col].mean()*100:.2f}%")
        else:
            vals.append(f"{sub[col].mean():.2f}")
    report += f"| {name} | {vals[0]} | {vals[1]} | {vals[2]} |\n"

report += """
## 七、最佳方案推荐

### 武器选择
1. 主武器: M416（最全能，中近距离首选）
2. 副武器: Kar98k/AWM（远距离）或 S686（近战爆发）
3. 备选: SCAR-L（稳定性好）、AKM（伤害高）

### 移动策略
1. 最佳移动距离: 2000-3000米
2. 前期: 快速落地搜集，移动<500米
3. 中期: 根据毒圈转移，1000-2000米
4. 后期: 卡点为主，减少移动

### 战斗策略
1. 近距离(0-50m): 霰弹枪 > 冲锋枪
2. 中距离(50-200m): 突击步枪
3. 远距离(200m+): 狙击枪

### 团队协作
1. 四排吃鸡率最高（4%）
2. 助攻很重要：有助攻队伍吃鸡率是无助攻的6.5倍
3. 分工明确：突击手、狙击手、支援手

### 时间节奏
1. 前期(0-5min): 避免落地成盒
2. 中期(5-15min): 选择性交战
3. 后期(15min+): 卡点为主
"""

with open(os.path.join(output_path, 'reports', '7_detailed_analysis_report.md'), 'w', encoding='utf-8') as f:
    f.write(report)

print("\n详细分析完成！")
print(f"报告已保存: {os.path.join(output_path, 'reports', '7_detailed_analysis_report.md')}")
