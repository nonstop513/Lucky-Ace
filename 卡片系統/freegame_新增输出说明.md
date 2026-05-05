# freegame 函数新增输出说明

## 修改概述

freegame() 函数现在返回 7 个值（原来是 2 个），新增了详细的统计信息。

**重要区别**：与 basegame 不同，freegame 包含多个 spin（高表和低表混合），所以所有统计数据都是**累加所有 spin 的总和**。

## 返回值说明

```python
results = freegame(n, ...)

# 解包所有返回值
(total_scores,              # 向量: 每场 freegame 的总分数
 non_zero_spin_counts,      # 向量: 每场中分数不为0的spin次数
 combo_counts,              # 向量: 每场所有spin的combo总数
 golden_symbol_counts,      # 向量: 每场所有spin的黄金符号总数
 golden_converted_counts,   # 向量: 每场所有spin的黄金转wild总数
 wild_eliminated_counts,    # 向量: 每场所有spin的wild消除总数
 cascade_details_matrix     # 矩阵 [n×3]: 详情统计
) = results
```

## 详细说明

### 1. **non_zero_spin_counts** (向量) - **新修改**
- 长度: n
- 含义: 每场 freegame 中**分数不为0的 spin 次数**
- 说明: 统计每场游戏中有多少次 spin 获得了分数（分数>0）
- 示例: `[8, 0, 10, 5, ...]` 表示第1场有8次spin得分，第2场所有spin都没得分，第3场有10次spin得分等

### 2. **combo_counts** (向量)
- 长度: n
- 含义: 每场 freegame 中所有 spin 的 combo 数**累加总和**
- 示例: `[15, 0, 28, 12, ...]` 表示第1场总共有15次combo（所有spin加起来），第2场没有得分，第3场总共28次combo等

### 3. **golden_symbol_counts** (向量)
- 长度: n
- 含义: 每场 freegame 中所有 spin 出现的黄金符号**累加总数**
- 包含: 所有 spin 的初始版面和后续补充的黄金符号（符号值 11-18）
- 示例: `[25, 38, 15, 0, ...]`

### 4. **golden_converted_counts** (向量)
- 长度: n
- 含义: 每场 freegame 中所有 spin 的黄金符号转换为 wild 的**累加总数**
- 示例: `[12, 20, 8, 0, ...]`

### 5. **wild_eliminated_counts** (向量)
- 长度: n
- 含义: 每场 freegame 中所有 spin 的 wild 被消除的**累加总数**
- 示例: `[15, 8, 22, 0, ...]`

### 6. **cascade_details_matrix** (矩阵)
- 形状: (n, 3)
- 每行对应一场 freegame 的**所有 spin 累加统计**，三列分别表示:
  - **列 0**: 所有 spin 中有黄金符号消除的 cascade 总次数
  - **列 1**: 所有 spin 中 WW2(randomwild) 触发的总次数
  - **列 2**: 所有 spin 中 WW2 触发后有消除的总次数

示例:
```python
cascade_details_matrix = np.array([
    [12, 3, 2],  # 第1场: 12次cascade有黄金, WW2触发3次, 其中2次有消除
    [0, 0, 0],   # 第2场: 没有黄金消除, WW2未触发
    [18, 5, 4],  # 第3场: 18次cascade有黄金, WW2触发5次, 其中4次有消除
    ...
])
```

## 重要差异：freegame vs basegame

| 特性 | basegame | freegame |
|------|----------|----------|
| **Spin 数量** | 每场1个spin | 每场多个spin（高低表混合）|
| **统计方式** | 单个spin的统计 | **所有spin累加**的统计 |
| **WW2触发** | 每场最多1次 | 每场可多次触发 |
| **场次信息** | 无 | 返回分数不为0的spin次数 |

## 使用示例

```python
from simulation_clean import freegame, configs, freeGameSurface, \
    freeGameHighSurface, linkpoint, freeGameHighSymbolWeight, \
    freeGameLowSymbolWeight, freeGameSymbolHighA, freeGameSymbolHighK, \
    freeGameSymbolHighQ, freeGameSymbolHighJ, freeGameSymbolLow, \
    freeGameHighRandomwildA, freeGameHighRandomwildK, \
    freeGameHighRandomwildQ, freeGameHighRandomwildJ, freeGameLowRandomwild

# 运行模拟
n = 10000
results = freegame(n, trigger_c1_count=3,
                   freeGameSurface=freeGameSurface,
                   configs=configs,
                   freeGameHighSurface=freeGameHighSurface,
                   linkpoint=linkpoint,
                   freeGameHighSymbolWeight=freeGameHighSymbolWeight,
                   freeGameLowSymbolWeight=freeGameLowSymbolWeight,
                   freeGameSymbolHighA=freeGameSymbolHighA,
                   freeGameSymbolHighK=freeGameSymbolHighK,
                   freeGameSymbolHighQ=freeGameSymbolHighQ,
                   freeGameSymbolHighJ=freeGameSymbolHighJ,
                   freeGameSymbolLow=freeGameSymbolLow,
                   freeGameHighRandomwildA=freeGameHighRandomwildA,
                   freeGameHighRandomwildK=freeGameHighRandomwildK,
                   freeGameHighRandomwildQ=freeGameHighRandomwildQ,
                   freeGameHighRandomwildJ=freeGameHighRandomwildJ,
                   freeGameLowRandomwild=freeGameLowRandomwild)

# 解包结果
(total_scores, non_zero_spin_counts, combo_counts, golden_symbol_counts,
 golden_converted_counts, wild_eliminated_counts, cascade_details_matrix) = results

# 基础统计
print(f"平均分数: {total_scores.mean():.2f}")
print(f"平均分数不为0的spin次数: {non_zero_spin_counts.mean():.2f}")

# 累加统计（所有spin的总和）
print(f"\n每场游戏的累加统计:")
print(f"平均 Combo 总数: {combo_counts.mean():.2f}")
print(f"平均黄金符号总数: {golden_symbol_counts.mean():.2f}")
print(f"平均黄金转 Wild 总数: {golden_converted_counts.mean():.2f}")
print(f"平均 Wild 被消除总数: {wild_eliminated_counts.mean():.2f}")

# 每个得分spin的平均表现
valid_games = non_zero_spin_counts > 0
if valid_games.sum() > 0:
    print(f"\n每个得分 Spin 的平均表现:")
    print(f"平均 Combo: {(combo_counts[valid_games] / non_zero_spin_counts[valid_games]).mean():.2f}")
    print(f"平均黄金符号: {(golden_symbol_counts[valid_games] / non_zero_spin_counts[valid_games]).mean():.2f}")

# WW2分析
print(f"\nWW2 统计:")
print(f"平均 WW2 触发次数: {cascade_details_matrix[:, 1].mean():.2f}")
print(f"WW2 平均有消除次数: {cascade_details_matrix[:, 2].mean():.2f}")
ww2_games = cascade_details_matrix[:, 1] > 0
if ww2_games.sum() > 0:
    elim_rate = cascade_details_matrix[ww2_games, 2].sum() / cascade_details_matrix[ww2_games, 1].sum()
    print(f"WW2 触发后有消除的比例: {elim_rate * 100:.2f}%")
```

## 注意事项

1. 所有统计数据都是**累加所有 spin 的总和**，不是单个 spin 的数据
2. `non_zero_spin_counts` 统计的是**分数不为0的 spin 次数**，不是总 spin 次数
3. 一场 freegame 通常包含 10 个 spin（可能因 retrigger 而增加），但可能有些 spin 分数为0
4. WW2 在 freegame 中可以多次触发（与 basegame 不同）
5. cascade_details_matrix 的三列都是累加值
6. 若要计算"每个得分 spin 的平均值"，需要除以 non_zero_spin_counts：`combo_counts / non_zero_spin_counts`（注意处理除以0的情况）
