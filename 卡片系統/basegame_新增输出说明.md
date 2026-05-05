# basegame 函数新增输出说明

## 修改概述

basegame() 函数现在返回 8 个值（原来是 3 个），新增了详细的统计信息。

## 返回值说明

```python
results = basegame(n, baseGameSurface, ...)

# 解包所有返回值
(total_scores,              # 向量: 每次spin的总分数
 c1_trigger_count,          # 标量: 触发免费游戏的总次数
 c1_trigger_vector,         # 向量: 每次spin是否触发(0或1)
 combo_counts,              # 向量: 每次spin的combo数
 golden_symbol_counts,      # 向量: 每次spin总共出现的黄金符号数
 golden_converted_counts,   # 向量: 黄金符号转换为wild的数量
 wild_eliminated_counts,    # 向量: wild被消除的数量
 cascade_details_matrix     # 矩阵: 每次spin的cascade详情 [n x 3]
) = results
```

## 详细说明

### 1. **combo_counts** (向量)
- 长度: n
- 含义: 每次spin结束时的combo数（连锁反应次数）
- 示例: `[3, 0, 5, 2, ...]` 表示第1场有3次combo，第2场没有得分（0次），第3场有5次combo等

### 2. **golden_symbol_counts** (向量)
- 长度: n
- 含义: 每次spin总共出现的黄金符号数量（包括初始版面和后续补充的）
- 包含: 符号值在 11-18 之间的所有黄金符号
- 示例: `[5, 8, 3, 0, ...]`

### 3. **golden_converted_counts** (向量)
- 长度: n
- 含义: 有多少个黄金符号被转换为普通wild（符号0）
- 说明: 黄金符号在得分路径中会被转换为wild而不是被消除
- 示例: `[2, 4, 1, 0, ...]`

### 4. **wild_eliminated_counts** (向量)
- 长度: n
- 含义: 有多少颗普通wild（符号0或1）被消除
- 说明: 统计在消除阶段被移除的wild符号数量
- 示例: `[3, 1, 5, 0, ...]`

### 5. **cascade_details_matrix** (矩阵)
- 形状: (n, 3)
- 每行对应一次spin，三列分别表示:
  - **列 0**: 有黄金符号消除的cascade次数
  - **列 1**: WW2(randomwild)是否触发 (0=未触发, 1=触发)
  - **列 2**: WW2触发后是否有消除 (0=没有, 1=有)

示例:
```python
cascade_details_matrix = np.array([
    [2, 1, 0],  # 第1场: 2次cascade有黄金, WW2触发但没有后续消除
    [0, 0, 0],  # 第2场: 没有黄金消除, WW2未触发
    [3, 1, 1],  # 第3场: 3次cascade有黄金, WW2触发且有消除
    ...
])
```

## 使用示例

```python
from simulation_clean import basegame, baseGameSurface, linkpoint, \
    baseGameHighSymbolWeight, baseGameSymbolHigh, baseGameHighRandomwild, \
    baseGameLowSymbolWeight, baseGameSymbolLow, baseGameLowRandomwild

# 运行模拟
n = 10000
results = basegame(n, baseGameSurface,
                   baseGameHighSymbolWeight=baseGameHighSymbolWeight,
                   baseGameSymbolHigh=baseGameSymbolHigh,
                   baseGameHighRandomwild=baseGameHighRandomwild,
                   baseGameLowSymbolWeight=baseGameLowSymbolWeight,
                   baseGameSymbolLow=baseGameSymbolLow,
                   baseGameLowRandomwild=baseGameLowRandomwild,
                   linkpoint=linkpoint)

# 解包结果
(total_scores, c1_trigger_count, c1_trigger_vector, combo_counts, 
 golden_symbol_counts, golden_converted_counts, wild_eliminated_counts, 
 cascade_details_matrix) = results

# 统计分析
print(f"平均 Combo 数: {combo_counts.mean():.2f}")
print(f"平均黄金符号数: {golden_symbol_counts.mean():.2f}")
print(f"平均黄金转 Wild 数: {golden_converted_counts.mean():.2f}")
print(f"平均 Wild 被消除数: {wild_eliminated_counts.mean():.2f}")
print(f"WW2 触发率: {(cascade_details_matrix[:, 1] > 0).sum() / n * 100:.2f}%")

# 筛选有高combo的游戏
high_combo_games = combo_counts >= 5
print(f"高combo游戏(>=5)占比: {high_combo_games.sum() / n * 100:.2f}%")
print(f"高combo游戏平均分数: {total_scores[high_combo_games].mean():.2f}")

# 分析WW2效果
ww2_triggered = cascade_details_matrix[:, 1] > 0
ww2_with_elim = cascade_details_matrix[:, 2] > 0
print(f"WW2触发后有消除的概率: {ww2_with_elim.sum() / max(1, ww2_triggered.sum()) * 100:.2f}%")
```

## 注意事项

1. 所有向量的长度都是 n（模拟场次）
2. cascade_details_matrix 的第2、3列是二进制标志（0或1）
3. WW2(randomwild) 在 basegame 中每次spin最多触发一次
4. 黄金符号范围: 符号值 11-18（对应黄金版的 M1-M4 和 A-J）
