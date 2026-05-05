#%%
import xlwings as xw
def save_as_values(source_file, target_file):
    wb = xw.Book(source_file)
    for sheet in wb.sheets:
        sheet.used_range.value = sheet.used_range.value 
    wb.save(target_file)
    wb.close()
save_as_values("OP Jack Pot.xlsx", "OP Jack Pot_R.xlsx")

# %%
import numpy as np
import xlwings as xw
import time
import argparse

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False

# ----------------- CONFIG -----------------
EXCEL_FILE = r"H016 1 93.xlsx"   # 若不在同一目錄請填完整路徑
SHEET_NAME = "廢棄"
# 儲存從Excel讀取的實際數值
P_RANGE = None   # 將儲存從B2:B53讀取的原始機率數值
C_RANGE = None   # 將儲存從D2:D53讀取的重轉率數值
OUT_RANGE = "E2:E53" # 寫出模擬得到的經驗機率
SEED = 12345

# 全域變數儲存模擬結果（可在Jupyter中直接存取）
counts = None        # 每個事件的接受次數
sim_pi = None        # 模擬得到的經驗機率
redraw_counts = None # 每次模擬的重抽次數 (長度為 n_accept)
p = None            # 正規化後的原始機率
c = None            # 重抽機率
# ----------------------------

# %%
import numpy as np
import time
try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False
    print("Numba not available — will use pure numpy fallback (slower).")

# -------------------------
# Alias table builder
# -------------------------
def build_alias_table(p):
    """
    Build alias table for categorical sampling.
    Returns (prob, alias) arrays where:
      - prob[i] is the probability threshold for column i
      - alias[i] is the alias index for column i
    """
    p = np.asarray(p, dtype=np.float64)
    n = p.size
    if n == 0:
        return np.array([]), np.array([], dtype=np.int64)
    norm = p * n / p.sum()    # scaled to sum = n
    prob = np.zeros(n, dtype=np.float64)
    alias = np.zeros(n, dtype=np.int64)

    small = []
    large = []
    for i, v in enumerate(norm):
        if v < 1.0:
            small.append(i)
        else:
            large.append(i)

    while small and large:
        s = small.pop()
        l = large.pop()
        prob[s] = norm[s]
        alias[s] = l
        norm[l] = (norm[l] + norm[s]) - 1.0
        if norm[l] < 1.0:
            small.append(l)
        else:
            large.append(l)

    # remaining
    for leftover in large + small:
        prob[leftover] = 1.0
        alias[leftover] = leftover

    return prob, alias.astype(np.int64)

# -------------------------
# Numba-accelerated simulator (if numba available)
# -------------------------
if HAVE_NUMBA:
    @njit
    def _simulate_alias_accept_numba_with_individual_redraws(prob, alias, a_arr, n_accept):
        """
        prob: 1d float64, length n
        alias: 1d int64, length n
        a_arr: 1d float64 acceptance probabilities (a = 1 - c), length n
        n_accept: int, number of accepted events to collect
        Returns counts (int64 array length n), individual_redraws (int64 array length n_accept)
        """
        n = prob.shape[0]
        counts = np.zeros(n, dtype=np.int64)
        individual_redraws = np.zeros(n_accept, dtype=np.int64)  # 記錄每次模擬的重抽次數
        accepted = 0
        
        # loop until we collect n_accept accepted events
        while accepted < n_accept:
            redraws_this_round = 0
            
            while True:  # 持續重抽直到接受
                # alias sample: choose column uniformly [0, n)
                u = np.random.random()
                col = int(u * n)   # in [0, n-1]
                # decide primary/alias
                u2 = np.random.random()
                if u2 < prob[col]:
                    idx = col
                else:
                    idx = alias[col]
                # acceptance test using a_arr[idx]
                u3 = np.random.random()
                if u3 < a_arr[idx]:
                    # 接受這次模擬
                    counts[idx] += 1
                    individual_redraws[accepted] = redraws_this_round
                    accepted += 1
                    break
                else:
                    # 重抽
                    redraws_this_round += 1
                    
        return counts, individual_redraws

# -------------------------
# Pure numpy fallback (vectorized-ish)
# -------------------------
def _simulate_alias_accept_numpy_with_individual_redraws(prob, alias, a_arr, n_accept):
    """
    Pure numpy version: 逐一模擬每次接受事件，記錄個別重抽次數
    Returns counts and individual_redraws (length n_accept)
    """
    n = prob.shape[0]
    counts = np.zeros(n, dtype=np.int64)
    individual_redraws = np.zeros(n_accept, dtype=np.int64)
    accepted = 0
    rng = np.random.default_rng()
    
    while accepted < n_accept:
        redraws_this_round = 0
        
        while True:  # 持續重抽直到接受
            # alias sample: choose column uniformly [0, n)
            u = rng.random()
            col = int(u * n)
            # decide primary/alias
            u2 = rng.random()
            if u2 < prob[col]:
                idx = col
            else:
                idx = alias[col]
            # acceptance test using a_arr[idx]
            u3 = rng.random()
            if u3 < a_arr[idx]:
                # 接受這次模擬
                counts[idx] += 1
                individual_redraws[accepted] = redraws_this_round
                accepted += 1
                break
            else:
                # 重抽
                redraws_this_round += 1
                
    return counts, individual_redraws

# -------------------------
# Public simulation wrapper
# -------------------------
def simulate_redraw(p, c, n_accept=1_000_000):
    """
    Simulate the redraw mechanism until collect n_accept accepted events.
    p: original probabilities (length m, sum doesn't have to be 1 but should be positive)
    c: redraw probabilities (length m, each in [0,1])
    Returns: sim_counts (int array length m), sim_pi (float array length m), redraw_counts (int array length m)
    """
    p = np.asarray(p, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    if p.shape != c.shape:
        raise ValueError("p and c must have same shape")
    if np.any(c < 0) or np.any(c > 1):
        raise ValueError("c values must be in [0,1]")

    # acceptance probabilities
    a = 1.0 - c
    # normalize p just in case (optional)
    if abs(p.sum() - 1.0) > 1e-12:
        p = p / p.sum()

    prob, alias = build_alias_table(p)

    t0 = time.time()
    if HAVE_NUMBA:
        counts, individual_redraws = _simulate_alias_accept_numba_with_individual_redraws(prob, alias, a, n_accept)
    else:
        counts, individual_redraws = _simulate_alias_accept_numpy_with_individual_redraws(prob, alias, a, n_accept)
    t1 = time.time()

    sim_pi = counts.astype(np.float64) / counts.sum()
    
    # 顯示重抽統計
    print(f"Simulated {n_accept:,} accepted events in {t1-t0:.3f}s using {'numba' if HAVE_NUMBA else 'numpy'}")
    print(f"總重抽次數: {individual_redraws.sum():,}")
    print(f"平均每次接受事件需要重抽: {individual_redraws.sum() / n_accept:.2f} 次")
    
    # 顯示前10次模擬的重抽次數
    print("前10次模擬的重抽次數:")
    for i in range(min(10, len(individual_redraws))):
        print(f"  第{i+1}次模擬: 重抽{individual_redraws[i]}次")
        
    # 顯示重抽次數的分佈統計
    unique_redraws, redraw_freq = np.unique(individual_redraws, return_counts=True)
    print(f"\n重抽次數分佈:")
    for redraws, freq in zip(unique_redraws[:10], redraw_freq[:10]):  # 顯示前10種重抽次數
        print(f"  重抽{redraws}次: {freq}次模擬 ({freq/n_accept*100:.2f}%)")
    
    return counts, sim_pi, individual_redraws
# %%
# 主程式：從Excel動態抽取資料並進行模擬
def main():
    global P_RANGE, C_RANGE, counts, sim_pi, redraw_counts, p, c
    
    # 從Excel讀取資料並儲存到變數中
    try:
        wb = xw.Book(EXCEL_FILE)
        ws = wb.sheets[SHEET_NAME]
        
        # 讀取實際數值並儲存到P_RANGE和C_RANGE
        P_RANGE = ws.range("B2:B53").value
        C_RANGE = ws.range("D2:D53").value
        
        # 如果資料是單個值，轉換為列表
        if isinstance(P_RANGE, (int, float)):
            P_RANGE = [P_RANGE]
        if isinstance(C_RANGE, (int, float)):
            C_RANGE = [C_RANGE]
            
        print("=== 從Excel儲存的數值 ===")
        print(f"P_RANGE (前5個值): {P_RANGE[:5] if len(P_RANGE) > 5 else P_RANGE}")
        print(f"C_RANGE (前5個值): {C_RANGE[:5] if len(C_RANGE) > 5 else C_RANGE}")
        print(f"總共讀取了 {len(P_RANGE)} 筆P資料和 {len(C_RANGE)} 筆C資料")
        
        # 使用儲存的數值
        p_data = P_RANGE
        c_data = C_RANGE
        
    except Exception as e:
        print(f"從Excel讀取資料時發生錯誤: {e}")
        p_data = None
        c_data = None
    
    if p_data is None or c_data is None:
        print("無法從Excel檔案中抽取資料，改用隨機資料")
        # 備用方案：使用隨機資料
        rng = np.random.default_rng(SEED)
        p = rng.random(52)
        p = p / p.sum()
        c = rng.random(52) * 0.6
    else:
        # 使用從Excel抽取的資料
        p = np.array(p_data, dtype=np.float64)
        c = np.array(c_data, dtype=np.float64)
        
        # 正規化p使其總和為1
        if p.sum() > 0:
            p = p / p.sum()
        else:
            print("警告：P資料總和為0，無法正規化")
            return
    
    print(f"使用 {len(p)} 組資料進行模擬")
    print(f"P資料前5個值: {p[:5]}")
    print(f"C資料前5個值: {c[:5]}")
    
    # 進行模擬並儲存結果到全域變數
    N = 1000000
    counts, sim_pi, redraw_counts = simulate_redraw(p, c, n_accept=N)
    
    print(f"\n=== 結果已儲存到全域變數 ===")
    print(f"counts: 每個事件的接受次數 (長度: {len(counts)})")
    print(f"sim_pi: 模擬得到的經驗機率 (長度: {len(sim_pi)})")
    print(f"redraw_counts: 每次模擬的重抽次數 (長度: {len(redraw_counts)} = {N})")
    print(f"p: 正規化後的原始機率 (長度: {len(p)})")
    print(f"c: 重抽機率 (長度: {len(c)})")
    print(f"\n現在您可以直接使用這些變數，例如：")
    print(f"redraw_counts[0]  # 第1次模擬重抽了幾次")
    print(f"redraw_counts[:10] # 前10次模擬的重抽次數")
    print(f"np.mean(redraw_counts) # 平均重抽次數")
    print(f"np.max(redraw_counts)  # 最多重抽次數")
    
    # 將結果寫回Excel
    try:
        wb = xw.Book(EXCEL_FILE)
        ws = wb.sheets[SHEET_NAME]
        
        # 寫入模擬結果到E欄
        result_range = f'E2:E{1+len(sim_pi)}'
        ws.range(result_range).value = [[val] for val in sim_pi]
        
        print(f"模擬結果已寫入 {result_range}")
        wb.save()
        
    except Exception as e:
        print(f"寫入Excel結果時發生錯誤: {e}")
        print("但模擬結果已儲存在全域變數中，可以直接使用！")

# 執行主程式
if __name__ == "__main__":
    main()
# %%
