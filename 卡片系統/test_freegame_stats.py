#%%
from simulation_clean import freegame, configs, linkpoint, \
    freeGameSurface, freeGameHighSurface, freeGameHighSymbolWeight, freeGameLowSymbolWeight, \
    freeGameSymbolHighA, freeGameSymbolHighK, freeGameSymbolHighQ, freeGameSymbolHighJ, \
    freeGameSymbolLow, freeGameHighRandomwildA, freeGameHighRandomwildK, \
    freeGameHighRandomwildQ, freeGameHighRandomwildJ, freeGameLowRandomwild

#%%
# 测试运行 100 场 freegame
n = 100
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

#%%
# 解包结果
(total_scores, non_zero_spin_counts, combo_counts, 
 golden_symbol_counts, golden_converted_counts, wild_eliminated_counts, 
 cascade_details_matrix) = results

#%%
# 显示统计信息
print(f"模拟场次: {n}")
print(f"平均分数: {total_scores.mean():.2f}")
print(f"平均分数不为0的spin次数: {non_zero_spin_counts.mean():.2f}")
print(f"分数不为0的spin次数 - 最小: {non_zero_spin_counts.min()}, 最大: {non_zero_spin_counts.max()}")

print(f"\n=== 累加统计 (所有spin的总和) ===")
print(f"平均 Combo 总数: {combo_counts.mean():.2f}")
print(f"平均黄金符号总数: {golden_symbol_counts.mean():.2f}")
print(f"平均黄金转 Wild 总数: {golden_converted_counts.mean():.2f}")
print(f"平均 Wild 被消除总数: {wild_eliminated_counts.mean():.2f}")

#%%
# 显示 cascade 详情统计
print("\n=== Cascade 详情统计 (所有spin累加) ===")
print(f"平均有黄金消除的 cascade 总次数: {cascade_details_matrix[:, 0].mean():.2f}")
print(f"平均 WW2 触发总次数: {cascade_details_matrix[:, 1].mean():.2f}")
print(f"平均 WW2 有消除总次数: {cascade_details_matrix[:, 2].mean():.2f}")

#%%
# 显示前 10 场的详细数据
print("\n=== 前 10 场游戏详细数据 ===")
print("场次 | 分数   | 得分次数 | Combo | 黄金数 | 黄金转Wild | Wild消除 | [黄金Cascade, WW2触发, WW2消除]")
print("-" * 110)
for i in range(min(10, n)):
    print(f"{i+1:4d} | {total_scores[i]:6.0f} | {non_zero_spin_counts[i]:8d} | "
          f"{combo_counts[i]:5d} | {golden_symbol_counts[i]:6d} | "
          f"{golden_converted_counts[i]:10d} | {wild_eliminated_counts[i]:8d} | {cascade_details_matrix[i]}")

#%%
# 分析每个得分spin的平均表现
print("\n=== 每个得分 Spin 的平均表现 ===")
# 避免除以0
valid_games = non_zero_spin_counts > 0
if valid_games.sum() > 0:
    avg_combo_per_spin = combo_counts[valid_games] / non_zero_spin_counts[valid_games]
    avg_golden_per_spin = golden_symbol_counts[valid_games] / non_zero_spin_counts[valid_games]
    avg_golden_conv_per_spin = golden_converted_counts[valid_games] / non_zero_spin_counts[valid_games]
    avg_wild_elim_per_spin = wild_eliminated_counts[valid_games] / non_zero_spin_counts[valid_games]

    print(f"每个得分 Spin 平均 Combo 数: {avg_combo_per_spin.mean():.2f}")
    print(f"每个得分 Spin 平均黄金符号数: {avg_golden_per_spin.mean():.2f}")
    print(f"每个得分 Spin 平均黄金转 Wild 数: {avg_golden_conv_per_spin.mean():.2f}")
    print(f"每个得分 Spin 平均 Wild 消除数: {avg_wild_elim_per_spin.mean():.2f}")

#%%
