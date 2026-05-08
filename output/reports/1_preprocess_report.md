# 数据预处理与内存优化报告

## 1. 数据概况
- aggregate.csv: 849243行, 16列
- deaths.csv: 492918行, 14列

## 2. 缺失值处理
- aggregate.csv缺失值: 1221
- deaths.csv缺失值: 189256
- 处理方式: 数值列用中位数填充，分类列用众数填充

## 3. 内存优化
| 数据集 | 优化前(MB) | 优化后(MB) | 减少(MB) |
|--------|------------|------------|----------|
| aggregate.csv | 317.83 | 244.12 | 73.70 |
| deaths.csv | 192.20 | 133.53 | 58.67 |
| **合计** | 510.03 | 377.65 | 132.38 |

### 优化方法
- int64 → int8/int16/int32（根据数值范围）
- float64 → float32
- object → category（match_mode, party_size, map等）

## 4. 异常值处理
| 异常类型 | 数量 |
|----------|------|
| 存活时间>3小时 | 2 |
| 总人数>50且击杀比例>40% | 4 |
| 移动距离<1却有击杀 | 38 |
| 击杀距离为0 | 7082 |

处理方式: 异常记录保存到anomalies.csv后删除

## 5. 输出文件
- aggregate_clean.csv: 清洗后的aggregate数据
- deaths_clean.csv: 清洗后的deaths数据
- anomalies.csv: 异常记录
