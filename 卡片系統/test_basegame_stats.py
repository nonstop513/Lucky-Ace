#%%
from simulation_clean import basegame, baseGameSurface, linkpoint, \
    baseGameHighSymbolWeight, baseGameSymbolHigh, baseGameHighRandomwild, \
    baseGameLowSymbolWeight, baseGameSymbolLow, baseGameLowRandomwild

#%%
# 测试运行 100 场 basegame
n = 100
results = basegame(n, baseGameSurface,
                   baseGameHighSymbolWeight=baseGameHighSymbolWeight,
                   baseGameSymbolHigh=baseGameSymbolHigh,
                   baseGameHighRandomwild=baseGameHighRandomwild,
                   baseGameLowSymbolWeight=baseGameLowSymbolWeight,
                   baseGameSymbolLow=baseGameSymbolLow,
                   baseGameLowRandomwild=baseGameLowRandomwild,
                   linkpoint=linkpoint)

#%%
# 解包结果
(total_scores, c1_trigger_count, c1_trigger_vector, combo_counts, 
 golden_symbol_counts, golden_converted_counts, wild_eliminated_counts, 
 cascade_details_matrix) = results

#%%
# 显示统计信息
print(f"模拟场次: {n}")
print(f"平均分数: {total_scores.mean():.2f}")
print(f"免费游戏触发次数: {c1_trigger_count}")
print(f"触发率: {c1_trigger_count/n*100:.2f}%")
print(f"\n平均 Combo 数: {combo_counts.mean():.2f}")
print(f"平均黄金符号数: {golden_symbol_counts.mean():.2f}")
print(f"平均黄金转 Wild 数: {golden_converted_counts.mean():.2f}")
print(f"平均 Wild 被消除数: {wild_eliminated_counts.mean():.2f}")

#%%
# 显示 cascade 详情统计
print("\n=== Cascade 详情统计 ===")
print(f"平均有黄金消除的 cascade 次数: {cascade_details_matrix[:, 0].mean():.2f}")
print(f"WW2(randomwild) 触发率: {(cascade_details_matrix[:, 1] > 0).sum() / n * 100:.2f}%")
print(f"WW2 触发后有消除的概率: {(cascade_details_matrix[:, 2] > 0).sum() / max(1, (cascade_details_matrix[:, 1] > 0).sum()) * 100:.2f}%")

#%%
# 显示前 10 场的详细数据
print("\n=== 前 10 场游戏详细数据 ===")
print("场次 | 分数 | Combo | 黄金数 | 黄金转Wild | Wild消除 | [黄金Cascade, WW2触发, WW2消除]")
print("-" * 90)
for i in range(min(10, n)):
    print(f"{i+1:4d} | {total_scores[i]:6.0f} | {combo_counts[i]:5d} | {golden_symbol_counts[i]:6d} | "
          f"{golden_converted_counts[i]:10d} | {wild_eliminated_counts[i]:8d} | {cascade_details_matrix[i]}")

#%%
