#%%
import re
import numpy as np
import math
from numba import jit, njit, types
from numba.typed import Dict
import numba

def extract_all_js_vars_numpy(filename, dtype=float):
    with open(filename, encoding='utf-8') as f:
        js = f.read()
    results = {}
    for m in re.finditer(r'const (\w+) = (.*?);', js, re.DOTALL):
        name = m.group(1)
        arr_str = m.group(2)
        arr_str = arr_str.replace('null', 'np.nan').replace('true', 'True').replace('false', 'False')
        try:
            arr = eval(arr_str, {"np": np, "True": True, "False": False})
            np_arr = np.array(arr, dtype=dtype)
            results[name] = np_arr
        except Exception:
            pass
    return results

# 使用
all_arrays = extract_all_js_vars_numpy('data.js')
globals().update(all_arrays)

# 預編譯和緩存常用的數據結構
@njit
def get_precompiled_data():
    """預編譯常用數據結構以提升性能"""
    symbol_to_lp = np.full(19, -1, dtype=np.int32)
    for i in range(4):
        symbol_to_lp[3+i] = i
        symbol_to_lp[11+i] = i
    for i in range(4):
        symbol_to_lp[7+i] = 4+i
        symbol_to_lp[15+i] = 4+i
    return symbol_to_lp

# 全局預編譯數據
PRECOMPILED_SYMBOL_TO_LP = get_precompiled_data()

@njit
def sample_sequences_weighted_numba(weight_array, content_array, n, seed=None):
    """
    Numba加速版本的加權抽樣函數
    """
    if seed is not None:
        np.random.seed(seed)
    
    lines, length = weight_array.shape
    output = np.zeros((lines, n), dtype=content_array.dtype)
    
    for i in range(lines):
        w = weight_array[i]
        w_sum = np.sum(w)
        if w_sum == 0:
            # 如果權重全為0，隨機選擇
            for j in range(n):
                start = np.random.randint(0, length)
                idx = (start + j) % length
                output[i, j] = content_array[i, idx]
        else:
            # 加權隨機抽一個位置
            prob = w / w_sum
            cumsum = np.cumsum(prob)
            r = np.random.random()
            start = 0
            for k in range(length):
                if r <= cumsum[k]:
                    start = k
                    break
            
            # 從start開始取n個連續元素
            for j in range(n):
                idx = (start + j) % length
                output[i, j] = content_array[i, idx]
    
    return output

@njit
def build_symbol_to_linkpoint_numba():
    """
    Numba加速版本的符號映射建立函數 - 使用預編譯版本
    """
    return PRECOMPILED_SYMBOL_TO_LP

@njit
def waygame_fullscore_numba(board, linkpoint):
    """
    Numba加速版本的計分函數
    """
    symbol_to_lp = build_symbol_to_linkpoint_numba()
    total_score = 0
    details = np.zeros((8,3), dtype=np.int32)
    rows, cols = board.shape
    
    for symbol_lp in range(8):  # 0~3:M1~M4, 4~7:A~J
        valid_symbol = np.where(symbol_to_lp == symbol_lp)[0]
        
        for c0 in range(cols):
            # 檢查起點是否有效
            symbol_idx = int(board[0, c0])
            can_start = False
            
            if symbol_idx in (0, 1):  # Wild符號可以作為任何符號的起點
                can_start = True
            elif symbol_idx == 2:  # C1符號不能作為起點
                can_start = False
            elif symbol_idx < len(symbol_to_lp) and symbol_to_lp[symbol_idx] == symbol_lp:
                can_start = True
            
            if not can_start:
                continue
            
            # 建立匹配遮罩
            mask_lengths = np.zeros(rows, dtype=np.int32)
            mask = np.zeros((rows, cols), dtype=np.int32)
            
            for r in range(rows):
                count = 0
                if r == 0:
                    if (board[0, c0] in valid_symbol) or (board[0, c0] in (0,1)):
                        mask[r, count] = c0
                        count = 1
                else:
                    for c in range(cols):
                        s = board[r, c]
                        if s in (0,1) or s in valid_symbol:
                            if s != 2:
                                mask[r, count] = c
                                count += 1
                    if count == 0:
                        break
                mask_lengths[r] = count
            
            # 計算最大連線長度和路徑數
            max_conn = 0
            max_ways = 0
            for conn in range(3, 6):
                if conn <= len(mask_lengths) and np.all(mask_lengths[:conn] > 0):
                    ways = 1
                    for layer in range(conn):
                        ways *= mask_lengths[layer]
                    if ways > 0 and conn > max_conn:
                        max_conn = conn
                        max_ways = ways
            
            if max_conn >= 3:
                details[symbol_lp, max_conn-3] += max_ways
    
    # 計算總分
    if linkpoint.shape == (3,8):
        linkpoint_t = linkpoint.T
    else:
        linkpoint_t = linkpoint
    
    total_score = np.sum(details * linkpoint_t)
    return total_score, details

@njit
def point_numba(weight_array, reel_array, initial_board, linkpoint, rdwild_values, rdwild_weights, seed=None):
    """
    Numba加速版本的遊戲主函數
    """
    if seed is not None:
        np.random.seed(seed)
    
    rows, cols = initial_board.shape
    board = initial_board.astype(np.int32).copy()
    total_score = 0
    random_wild_used = False
    golden_symbols_converted_this_round = 0
    cascade_count = 0
    
    while True:
        # randomwild判定
        if golden_symbols_converted_this_round > 0 and not random_wild_used:
            for _ in range(1):
                if random_wild_used:
                    break
                
                # 加權隨機選擇wild數量
                if np.sum(rdwild_weights) > 0:
                    prob = rdwild_weights / np.sum(rdwild_weights)
                    cumsum = np.cumsum(prob)
                    r = np.random.random()
                    chosen_idx = 0
                    for k in range(len(prob)):
                        if r <= cumsum[k]:
                            chosen_idx = k
                            break
                    wild_count = int(rdwild_values[chosen_idx])
                    
                    if wild_count > 0:
                        # 找出可替換的位置（R2~R5，非wild且非C1）
                        valid_positions = []
                        for r in range(1, rows):
                            for c in range(cols):
                                if board[r, c] not in (0, 1, 2):
                                    valid_positions.append(r * cols + c)
                        
                        # 隨機選擇位置替換為WILD
                        if len(valid_positions) >= wild_count:
                            # Fisher-Yates shuffle前wild_count個元素
                            for i in range(min(wild_count, len(valid_positions))):
                                j = np.random.randint(i, len(valid_positions))
                                valid_positions[i], valid_positions[j] = valid_positions[j], valid_positions[i]
                            
                            for i in range(wild_count):
                                pos = valid_positions[i]
                                r, c = pos // cols, pos % cols
                                board[r, c] = 0  # 替換為WILD
                            
                            random_wild_used = True
        
        golden_symbols_converted_this_round = 0
        
        score, details = waygame_fullscore_numba(board, linkpoint)
        
        if score == 0:
            break
        
        cascade_count += 1
        
        # 計算乘倍效果
        if cascade_count == 1:
            multiplier = 1
        elif cascade_count == 2:
            multiplier = 2
        elif cascade_count == 3:
            multiplier = 3
        else:
            multiplier = 5
            
        multiplied_score = score * multiplier
        total_score += multiplied_score
        
        # 找出有得分的符號位置並處理消除
        symbol_to_lp = build_symbol_to_linkpoint_numba()
        elimination_mask = np.zeros_like(board, dtype=np.bool_)
        golden_symbols_to_convert = []
        
        for symbol_lp in range(8):
            valid_symbol = np.where(symbol_to_lp == symbol_lp)[0]
            for c0 in range(cols):
                symbol_idx = int(board[0, c0])
                can_start = False
                
                if symbol_idx in (0, 1):
                    can_start = True
                elif symbol_idx == 2:
                    can_start = False
                elif symbol_idx < len(symbol_to_lp) and symbol_to_lp[symbol_idx] == symbol_lp:
                    can_start = True
                
                if not can_start:
                    continue
                
                # 建立匹配路徑
                mask_lengths = np.zeros(rows, dtype=np.int32)
                mask = np.zeros((rows, cols), dtype=np.int32)
                
                for r in range(rows):
                    count = 0
                    if r == 0:
                        if (board[0, c0] in valid_symbol) or (board[0, c0] in (0,1)):
                            mask[r, count] = c0
                            count = 1
                    else:
                        for c in range(cols):
                            s = board[r, c]
                            if s in (0,1) or s in valid_symbol:
                                if s != 2:
                                    mask[r, count] = c
                                    count += 1
                        if count == 0:
                            break
                    mask_lengths[r] = count
                
                # 找出最大連線長度
                max_conn = 0
                for conn in range(3, 6):
                    if conn <= len(mask_lengths) and np.all(mask_lengths[:conn] > 0):
                        ways = 1
                        for layer in range(conn):
                            ways *= mask_lengths[layer]
                        if ways > 0 and conn > max_conn:
                            max_conn = conn
                
                if max_conn >= 3:
                    for r in range(max_conn):
                        for idx in range(mask_lengths[r]):
                            c = mask[r, idx]
                            symbol = board[r, c]
                            if 11 <= symbol <= 18:
                                golden_symbols_to_convert.append(r * cols + c)
                            else:
                                elimination_mask[r, c] = True
        
        # 處理黃金符號轉換
        unique_golden = list(set(golden_symbols_to_convert))
        for pos in unique_golden:
            r, c = pos // cols, pos % cols
            if board[r, c] >= 11 and board[r, c] <= 18:
                board[r, c] = 0
                golden_symbols_converted_this_round += 1
        
        # 消除符號
        for r in range(rows):
            for c in range(cols):
                if elimination_mask[r, c]:
                    board[r, c] = -1
        
        # 重力下降
        for r in range(rows):
            non_empty = []
            for c in range(cols):
                if board[r, c] != -1:
                    non_empty.append(board[r, c])
            
            empty_count = cols - len(non_empty)
            for c in range(len(non_empty)):
                board[r, c] = non_empty[c]
            for c in range(len(non_empty), cols):
                board[r, c] = -1
        
        # 補充新符號
        for r in range(rows):
            for c in range(cols-1, -1, -1):
                if board[r, c] == -1:
                    new_symbols = sample_sequences_weighted_numba(
                        weight_array[r:r+1], reel_array[r:r+1], 1
                    )
                    board[r, c] = int(new_symbols[0, 0])
    
    return total_score, board

@njit
def freegame_point_numba(weight_array, reel_array, initial_board, linkpoint, rdwild_values, rdwild_weights, seed=None):
    """
    Numba加速版本的免費遊戲函數
    """
    if seed is not None:
        np.random.seed(seed)
    
    rows, cols = initial_board.shape
    board = initial_board.astype(np.int32).copy()
    total_score = 0
    random_wild_used = False
    golden_symbols_converted_this_round = 0
    cascade_count = 0
    
    while True:
        # randomwild判定
        if golden_symbols_converted_this_round > 0 and not random_wild_used:
            for _ in range(1):
                if random_wild_used:
                    break
                
                if np.sum(rdwild_weights) > 0:
                    prob = rdwild_weights / np.sum(rdwild_weights)
                    cumsum = np.cumsum(prob)
                    r = np.random.random()
                    chosen_idx = 0
                    for k in range(len(prob)):
                        if r <= cumsum[k]:
                            chosen_idx = k
                            break
                    wild_count = int(rdwild_values[chosen_idx])
                    
                    if wild_count > 0:
                        valid_positions = []
                        for r in range(1, rows):
                            for c in range(cols):
                                if board[r, c] not in (0, 1, 2):
                                    valid_positions.append(r * cols + c)
                        
                        if len(valid_positions) >= wild_count:
                            for i in range(min(wild_count, len(valid_positions))):
                                j = np.random.randint(i, len(valid_positions))
                                valid_positions[i], valid_positions[j] = valid_positions[j], valid_positions[i]
                            
                            for i in range(wild_count):
                                pos = valid_positions[i]
                                r, c = pos // cols, pos % cols
                                board[r, c] = 0
                            
                            random_wild_used = True
        
        golden_symbols_converted_this_round = 0
        
        score, details = waygame_fullscore_numba(board, linkpoint)
        
        if score == 0:
            break
        
        cascade_count += 1
        
        # Free Game乘倍係數
        if cascade_count == 1:
            multiplier = 2
        elif cascade_count == 2:
            multiplier = 4
        elif cascade_count == 3:
            multiplier = 6
        else:
            multiplier = 10
            
        multiplied_score = score * multiplier
        total_score += multiplied_score
        
        # 找出有得分的符號位置並處理消除
        symbol_to_lp = build_symbol_to_linkpoint_numba()
        elimination_mask = np.zeros_like(board, dtype=np.bool_)
        golden_symbols_to_convert = []
        
        for symbol_lp in range(8):
            valid_symbol = np.where(symbol_to_lp == symbol_lp)[0]
            for c0 in range(cols):
                symbol_idx = int(board[0, c0])
                can_start = False
                
                if symbol_idx in (0, 1):
                    can_start = True
                elif symbol_idx == 2:
                    can_start = False
                elif symbol_idx < len(symbol_to_lp) and symbol_to_lp[symbol_idx] == symbol_lp:
                    can_start = True
                
                if not can_start:
                    continue
                
                mask_lengths = np.zeros(rows, dtype=np.int32)
                mask = np.zeros((rows, cols), dtype=np.int32)
                
                for r in range(rows):
                    count = 0
                    if r == 0:
                        if (board[0, c0] in valid_symbol) or (board[0, c0] in (0,1)):
                            mask[r, count] = c0
                            count = 1
                    else:
                        for c in range(cols):
                            s = board[r, c]
                            if s in (0,1) or s in valid_symbol:
                                if s != 2:
                                    mask[r, count] = c
                                    count += 1
                        if count == 0:
                            break
                    mask_lengths[r] = count
                
                max_conn = 0
                for conn in range(3, 6):
                    if conn <= len(mask_lengths) and np.all(mask_lengths[:conn] > 0):
                        ways = 1
                        for layer in range(conn):
                            ways *= mask_lengths[layer]
                        if ways > 0 and conn > max_conn:
                            max_conn = conn
                
                if max_conn >= 3:
                    for r in range(max_conn):
                        for idx in range(mask_lengths[r]):
                            c = mask[r, idx]
                            symbol = board[r, c]
                            if 11 <= symbol <= 18:
                                golden_symbols_to_convert.append(r * cols + c)
                            else:
                                elimination_mask[r, c] = True
        
        # 處理黃金符號轉換
        unique_golden = list(set(golden_symbols_to_convert))
        for pos in unique_golden:
            r, c = pos // cols, pos % cols
            if board[r, c] >= 11 and board[r, c] <= 18:
                board[r, c] = 0
                golden_symbols_converted_this_round += 1
        
        # 消除符號
        for r in range(rows):
            for c in range(cols):
                if elimination_mask[r, c]:
                    board[r, c] = -1
        
        # 重力下降
        for r in range(rows):
            non_empty = []
            for c in range(cols):
                if board[r, c] != -1:
                    non_empty.append(board[r, c])
            
            empty_count = cols - len(non_empty)
            for c in range(len(non_empty)):
                board[r, c] = non_empty[c]
            for c in range(len(non_empty), cols):
                board[r, c] = -1
        
        # 補充新符號
        for r in range(rows):
            for c in range(cols-1, -1, -1):
                if board[r, c] == -1:
                    new_symbols = sample_sequences_weighted_numba(
                        weight_array[r:r+1], reel_array[r:r+1], 1
                    )
                    board[r, c] = int(new_symbols[0, 0])
    
    return total_score, board

# 包裝函數以支持原有接口
def sample_sequences_weighted(weight_array, content_array, n):
    return sample_sequences_weighted_numba(weight_array, content_array, n)

def build_symbol_to_linkpoint():
    return build_symbol_to_linkpoint_numba()

def waygame_fullscore(board, linkpoint):
    return waygame_fullscore_numba(board.astype(np.int32), linkpoint)

def point(weight_array, reel_array, initial_board, linkpoint, rdwild):
    rdwild_values = np.array(rdwild[0], dtype=np.float64)
    rdwild_weights = np.array(rdwild[1], dtype=np.float64)
    return point_numba(weight_array, reel_array, initial_board.astype(np.int32), 
                       linkpoint, rdwild_values, rdwild_weights)

def freegame_point(weight_array, reel_array, initial_board, linkpoint, rdwild, is_freegame=True):
    rdwild_values = np.array(rdwild[0], dtype=np.float64)
    rdwild_weights = np.array(rdwild[1], dtype=np.float64)
    return freegame_point_numba(weight_array, reel_array, initial_board.astype(np.int32),
                               linkpoint, rdwild_values, rdwild_weights)

@njit
def freegame_numba(n, configs, config_probs, symbol_names_data, high_surface_probs,
                   high_symbol_weight, high_symbol_reels, high_randomwilds,
                   low_symbol_weight, low_symbol_reel, low_randomwild,
                   linkpoint, max_spins=50, seed=None):
    """
    Numba加速版本的免費遊戲批量執行
    """
    if seed is not None:
        np.random.seed(seed)
    
    total_scores = np.zeros(n, dtype=np.float64)
    spin_counts = np.zeros((n, 2), dtype=np.int32)  # [高表場次, 低表場次]
    
    for game_round in range(n):
        # 選擇場次配置
        r = np.random.random()
        cumsum = np.cumsum(config_probs)
        chosen_config_idx = 0
        for i in range(len(config_probs)):
            if r <= cumsum[i]:
                chosen_config_idx = i
                break
        
        high_spins, low_spins = configs[chosen_config_idx]
        
        # 建立場次序列並隨機排列
        spin_sequence = np.concatenate((np.ones(high_spins, dtype=np.int32),
                                      np.zeros(low_spins, dtype=np.int32)))
        # Fisher-Yates shuffle
        for i in range(len(spin_sequence)-1, 0, -1):
            j = np.random.randint(0, i+1)
            spin_sequence[i], spin_sequence[j] = spin_sequence[j], spin_sequence[i]
        
        total_score = 0
        current_spin = 0
        high_spin_count = 0
        low_spin_count = 0
        
        while current_spin < len(spin_sequence) and current_spin < max_spins:
            spin_type = spin_sequence[current_spin]
            current_spin += 1
            
            if spin_type == 1:  # high table
                # 選擇高表符號
                r = np.random.random()
                cumsum = np.cumsum(high_surface_probs)
                chosen_symbol_idx = 0
                for i in range(len(high_surface_probs)):
                    if r <= cumsum[i]:
                        chosen_symbol_idx = i
                        break
                
                # 生成初始版面
                symbol_reel = high_symbol_reels[chosen_symbol_idx]
                initial_board = sample_sequences_weighted_numba(
                    high_symbol_weight, symbol_reel, 4
                ).astype(np.int32)
                
                # 執行遊戲
                randomwild_values = high_randomwilds[chosen_symbol_idx][0]
                randomwild_weights = high_randomwilds[chosen_symbol_idx][1]
                spin_score, final_board = freegame_point_numba(
                    low_symbol_weight, symbol_reel, initial_board,
                    linkpoint, randomwild_values, randomwild_weights
                )
                
                high_spin_count += 1
                
            else:  # low table
                initial_board = sample_sequences_weighted_numba(
                    low_symbol_weight, low_symbol_reel, 4
                ).astype(np.int32)
                
                spin_score, final_board = freegame_point_numba(
                    low_symbol_weight, low_symbol_reel, initial_board,
                    linkpoint, low_randomwild[0], low_randomwild[1]
                )
                
                low_spin_count += 1
            
            total_score += spin_score
            
            # 檢查Retrigger
            c1_count = np.sum(final_board == 2)
            if c1_count >= 3:
                # 增加5場: 1場高表 + 4場低表
                additional = np.array([1, 0, 0, 0, 0], dtype=np.int32)
                # 隨機排列
                for i in range(4, 0, -1):
                    j = np.random.randint(0, i+1)
                    additional[i], additional[j] = additional[j], additional[i]
                
                # 擴展序列
                new_sequence = np.concatenate((spin_sequence, additional))
                spin_sequence = new_sequence
        
        total_scores[game_round] = total_score
        spin_counts[game_round, 0] = high_spin_count
        spin_counts[game_round, 1] = low_spin_count
    
    return total_scores, spin_counts

@njit
def freegame_numba_extended(n, configs, config_probs, extended_probs, high_symbol_weight, 
                           high_symbol_reels, high_randomwilds, low_symbol_weight, 
                           low_symbol_reel, low_randomwild, linkpoint, max_spins=50, seed=None):
    """
    增強版 Numba 免費遊戲函數 - 支援擴展的高表符號選擇
    
    Args:
        extended_probs: [平均, 純A, 純K, 純Q, 純J] 5種選擇的權重
    """
    if seed is not None:
        np.random.seed(seed)
    
    total_scores = np.zeros(n, dtype=np.float64)
    spin_counts = np.zeros((n, 2), dtype=np.int32)  # [高表場次, 低表場次]
    
    for game_round in range(n):
        # 選擇場次配置
        r = np.random.random()
        cumsum = np.cumsum(config_probs)
        chosen_config_idx = 0
        for i in range(len(config_probs)):
            if r <= cumsum[i]:
                chosen_config_idx = i
                break
        
        high_spins, low_spins = configs[chosen_config_idx]
        
        # 建立場次序列並隨機排列
        spin_sequence = np.zeros(high_spins + low_spins, dtype=np.int32)
        # 填入高表標記
        for i in range(high_spins):
            spin_sequence[i] = 1
        # 其餘為低表（已經是0）
        
        # Fisher-Yates shuffle
        for i in range(len(spin_sequence)-1, 0, -1):
            j = np.random.randint(0, i+1)
            spin_sequence[i], spin_sequence[j] = spin_sequence[j], spin_sequence[i]
        
        total_score = 0
        current_spin = 0
        high_spin_count = 0
        low_spin_count = 0
        
        while current_spin < len(spin_sequence) and current_spin < max_spins:
            spin_type = spin_sequence[current_spin]
            current_spin += 1
            
            if spin_type == 1:  # high table
                # 使用擴展的符號選擇邏輯
                r = np.random.random()
                cumsum = np.cumsum(extended_probs)
                chosen_method = 0
                for i in range(len(extended_probs)):
                    if r <= cumsum[i]:
                        chosen_method = i
                        break
                
                if chosen_method == 0:
                    # 平均選擇：從 A,K,Q,J 中平均選擇
                    chosen_symbol_idx = np.random.randint(0, 4)
                else:
                    # 純符號選擇：chosen_method-1 對應 A(0), K(1), Q(2), J(3)
                    chosen_symbol_idx = chosen_method - 1
                
                # 生成初始版面
                symbol_reel = high_symbol_reels[chosen_symbol_idx]
                initial_board = sample_sequences_weighted_numba(
                    high_symbol_weight, symbol_reel, 4
                ).astype(np.int32)
                
                # 執行遊戲
                randomwild_values = high_randomwilds[chosen_symbol_idx][0]
                randomwild_weights = high_randomwilds[chosen_symbol_idx][1]
                spin_score, final_board = freegame_point_numba(
                    low_symbol_weight, symbol_reel, initial_board,
                    linkpoint, randomwild_values, randomwild_weights
                )
                
                high_spin_count += 1
                
            else:  # low table
                initial_board = sample_sequences_weighted_numba(
                    low_symbol_weight, low_symbol_reel, 4
                ).astype(np.int32)
                
                spin_score, final_board = freegame_point_numba(
                    low_symbol_weight, low_symbol_reel, initial_board,
                    linkpoint, low_randomwild[0], low_randomwild[1]
                )
                
                low_spin_count += 1
            
            total_score += spin_score
            
            # 檢查Retrigger
            c1_count = np.sum(final_board == 2)
            if c1_count >= 3:
                # 增加5場: 1場高表 + 4場低表
                additional = np.zeros(5, dtype=np.int32)
                additional[0] = 1  # 第一場是高表
                # 其餘4場是低表（已經是0）
                
                # 隨機排列新增的5場
                for i in range(4, 0, -1):
                    j = np.random.randint(0, i+1)
                    additional[i], additional[j] = additional[j], additional[i]
                
                # 擴展序列
                new_sequence = np.zeros(len(spin_sequence) + 5, dtype=np.int32)
                for i in range(len(spin_sequence)):
                    new_sequence[i] = spin_sequence[i]
                for i in range(5):
                    new_sequence[len(spin_sequence) + i] = additional[i]
                spin_sequence = new_sequence
        
        total_scores[game_round] = total_score
        spin_counts[game_round, 0] = high_spin_count
        spin_counts[game_round, 1] = low_spin_count
    
    return total_scores, spin_counts

@njit
def freegame_numba_matrix(n, configs, config_probs, symbol_selection_matrix, high_symbol_weight, 
                         high_symbol_reels, high_randomwilds, low_symbol_weight, 
                         low_symbol_reel, low_randomwild, linkpoint, max_spins=50, seed=None):
    """
    矩陣版 Numba 免費遊戲函數 - 支援每種場次配置獨立的符號選擇權重
    
    Args:
        symbol_selection_matrix: (11, 5) 矩陣，每列對應一種場次配置的符號選擇權重
                                [平均, 純A, 純K, 純Q, 純J]
    """
    if seed is not None:
        np.random.seed(seed)
    
    total_scores = np.zeros(n, dtype=np.float64)
    spin_counts = np.zeros((n, 2), dtype=np.int32)  # [高表場次, 低表場次]
    
    for game_round in range(n):
        # 選擇場次配置
        r = np.random.random()
        cumsum = np.cumsum(config_probs)
        chosen_config_idx = 0
        for i in range(len(config_probs)):
            if r <= cumsum[i]:
                chosen_config_idx = i
                break
        
        high_spins, low_spins = configs[chosen_config_idx]
        
        # 獲取該配置對應的符號選擇權重
        config_symbol_probs = symbol_selection_matrix[chosen_config_idx]
        
        # 建立場次序列並隨機排列
        spin_sequence = np.zeros(high_spins + low_spins, dtype=np.int32)
        # 填入高表標記
        for i in range(high_spins):
            spin_sequence[i] = 1
        # 其餘為低表（已經是0）
        
        # Fisher-Yates shuffle
        for i in range(len(spin_sequence)-1, 0, -1):
            j = np.random.randint(0, i+1)
            spin_sequence[i], spin_sequence[j] = spin_sequence[j], spin_sequence[i]
        
        total_score = 0
        current_spin = 0
        high_spin_count = 0
        low_spin_count = 0
        
        while current_spin < len(spin_sequence) and current_spin < max_spins:
            spin_type = spin_sequence[current_spin]
            current_spin += 1
            
            if spin_type == 1:  # high table
                # 使用該配置專屬的符號選擇邏輯
                r = np.random.random()
                cumsum = np.cumsum(config_symbol_probs)
                chosen_method = 0
                for i in range(len(config_symbol_probs)):
                    if r <= cumsum[i]:
                        chosen_method = i
                        break
                
                if chosen_method == 0:
                    # 平均選擇：從 A,K,Q,J 中平均選擇
                    chosen_symbol_idx = np.random.randint(0, 4)
                else:
                    # 純符號選擇：chosen_method-1 對應 A(0), K(1), Q(2), J(3)
                    chosen_symbol_idx = chosen_method - 1
                
                # 生成初始版面
                symbol_reel = high_symbol_reels[chosen_symbol_idx]
                initial_board = sample_sequences_weighted_numba(
                    high_symbol_weight, symbol_reel, 4
                ).astype(np.int32)
                
                # 執行遊戲
                randomwild_values = high_randomwilds[chosen_symbol_idx][0]
                randomwild_weights = high_randomwilds[chosen_symbol_idx][1]
                spin_score, final_board = freegame_point_numba(
                    low_symbol_weight, symbol_reel, initial_board,
                    linkpoint, randomwild_values, randomwild_weights
                )
                
                high_spin_count += 1
                
            else:  # low table
                initial_board = sample_sequences_weighted_numba(
                    low_symbol_weight, low_symbol_reel, 4
                ).astype(np.int32)
                
                spin_score, final_board = freegame_point_numba(
                    low_symbol_weight, low_symbol_reel, initial_board,
                    linkpoint, low_randomwild[0], low_randomwild[1]
                )
                
                low_spin_count += 1
            
            total_score += spin_score
            
            # 檢查Retrigger
            c1_count = np.sum(final_board == 2)
            if c1_count >= 3:
                # 增加5場: 1場高表 + 4場低表
                additional = np.zeros(5, dtype=np.int32)
                additional[0] = 1  # 第一場是高表
                # 其餘4場是低表（已經是0）
                
                # 隨機排列新增的5場
                for i in range(4, 0, -1):
                    j = np.random.randint(0, i+1)
                    additional[i], additional[j] = additional[j], additional[i]
                
                # 擴展序列
                new_sequence = np.zeros(len(spin_sequence) + 5, dtype=np.int32)
                for i in range(len(spin_sequence)):
                    new_sequence[i] = spin_sequence[i]
                for i in range(5):
                    new_sequence[len(spin_sequence) + i] = additional[i]
                spin_sequence = new_sequence
        
        total_scores[game_round] = total_score
        spin_counts[game_round, 0] = high_spin_count
        spin_counts[game_round, 1] = low_spin_count
    
    return total_scores, spin_counts

@njit
def freegame_numba_flat(n, configs, flat_probs, high_symbol_weight, 
                       high_symbol_reels, high_randomwilds, low_symbol_weight, 
                       low_symbol_reel, low_randomwild, linkpoint, max_spins=50, seed=None):
    """
    大矩陣直接抽取版 Numba 免費遊戲函數
    
    Args:
        flat_probs: 長度為 55 的陣列，代表 5×11 矩陣拉平後的權重
                   索引計算：symbol_type * 11 + config_idx
                   symbol_type: 0=平均, 1=純A, 2=純K, 3=純Q, 4=純J
                   config_idx: 0-10 對應 (0,10) 到 (10,0)
    """
    if seed is not None:
        np.random.seed(seed)
    
    total_scores = np.zeros(n, dtype=np.float64)
    spin_counts = np.zeros((n, 2), dtype=np.int32)  # [高表場次, 低表場次]
    
    for game_round in range(n):
        # 直接從 55 格中抽取一種組合
        r = np.random.random()
        cumsum = np.cumsum(flat_probs)
        chosen_flat_idx = 0
        for i in range(len(flat_probs)):
            if r <= cumsum[i]:
                chosen_flat_idx = i
                break
        
        # 解析選中的組合：symbol_type * 11 + config_idx
        symbol_type = chosen_flat_idx // 11
        config_idx = chosen_flat_idx % 11
        
        # 獲取場次配置
        high_spins, low_spins = configs[config_idx]
        
        # 建立場次序列並隨機排列
        spin_sequence = np.zeros(high_spins + low_spins, dtype=np.int32)
        # 填入高表標記
        for i in range(high_spins):
            spin_sequence[i] = 1
        # 其餘為低表（已經是0）
        
        # Fisher-Yates shuffle
        for i in range(len(spin_sequence)-1, 0, -1):
            j = np.random.randint(0, i+1)
            spin_sequence[i], spin_sequence[j] = spin_sequence[j], spin_sequence[i]
        
        total_score = 0
        current_spin = 0
        high_spin_count = 0
        low_spin_count = 0
        
        while current_spin < len(spin_sequence) and current_spin < max_spins:
            spin_type = spin_sequence[current_spin]
            current_spin += 1
            
            if spin_type == 1:  # high table
                # 根據symbol_type決定符號選擇
                if symbol_type == 0:
                    # 平均選擇：從 A,K,Q,J 中平均選擇
                    chosen_symbol_idx = np.random.randint(0, 4)
                else:
                    # 純符號選擇：symbol_type-1 對應 A(0), K(1), Q(2), J(3)
                    chosen_symbol_idx = symbol_type - 1
                
                # 生成初始版面
                symbol_reel = high_symbol_reels[chosen_symbol_idx]
                initial_board = sample_sequences_weighted_numba(
                    high_symbol_weight, symbol_reel, 4
                ).astype(np.int32)
                
                # 執行遊戲
                randomwild_values = high_randomwilds[chosen_symbol_idx][0]
                randomwild_weights = high_randomwilds[chosen_symbol_idx][1]
                spin_score, final_board = freegame_point_numba(
                    low_symbol_weight, symbol_reel, initial_board,
                    linkpoint, randomwild_values, randomwild_weights
                )
                
                high_spin_count += 1
                
            else:  # low table
                initial_board = sample_sequences_weighted_numba(
                    low_symbol_weight, low_symbol_reel, 4
                ).astype(np.int32)
                
                spin_score, final_board = freegame_point_numba(
                    low_symbol_weight, low_symbol_reel, initial_board,
                    linkpoint, low_randomwild[0], low_randomwild[1]
                )
                
                low_spin_count += 1
            
            total_score += spin_score
            
            # 檢查Retrigger
            c1_count = np.sum(final_board == 2)
            if c1_count >= 3:
                # 增加5場: 1場高表 + 4場低表
                additional = np.zeros(5, dtype=np.int32)
                additional[0] = 1  # 第一場是高表
                # 其餘4場是低表（已經是0）
                
                # 隨機排列新增的5場
                for i in range(4, 0, -1):
                    j = np.random.randint(0, i+1)
                    additional[i], additional[j] = additional[j], additional[i]
                
                # 擴展序列
                new_sequence = np.zeros(len(spin_sequence) + 5, dtype=np.int32)
                for i in range(len(spin_sequence)):
                    new_sequence[i] = spin_sequence[i]
                for i in range(5):
                    new_sequence[len(spin_sequence) + i] = additional[i]
                spin_sequence = new_sequence
        
        total_scores[game_round] = total_score
        spin_counts[game_round, 0] = high_spin_count
        spin_counts[game_round, 1] = low_spin_count
    
    return total_scores, spin_counts

@njit
def basegame_numba(n, surface_probs, table_symbol_weights, table_symbol_reels, 
                   high_randomwild_values, high_randomwild_weights,
                   low_randomwild_values, low_randomwild_weights, 
                   table_high_probs, table_low_probs, linkpoint, seed=None):
    """
    Numba加速版本的基本遊戲批量執行 - 正確處理高低表 Randomwild 和表格權重
    
    Args:
        n: 模擬次數
        surface_probs: [high_weight, low_weight] 高低表權重
        table_symbol_weights: 各張表的符號權重 (14, 5, 64)
        table_symbol_reels: 各張表的符號內容 (14, 5, 64)
        high_randomwild_values: 高表 Randomwild 數值
        high_randomwild_weights: 高表 Randomwild 權重
        low_randomwild_values: 低表 Randomwild 數值
        low_randomwild_weights: 低表 Randomwild 權重
        table_high_probs: 7張高表的權重
        table_low_probs: 7張低表的權重
        linkpoint: 分數表
        seed: 隨機種子
    """
    if seed is not None:
        np.random.seed(seed)
    
    total_scores = np.zeros(n, dtype=np.float64)
    c1_trigger_count = 0  # 計算C1>=3的遊戲場次
    
    # 正規化高低表權重
    total_surface_weight = surface_probs[0] + surface_probs[1]
    high_prob = surface_probs[0] / total_surface_weight
    
    # 正規化各表內部權重
    high_table_probs = table_high_probs / np.sum(table_high_probs)
    low_table_probs = table_low_probs / np.sum(table_low_probs)
    high_cumsum = np.cumsum(high_table_probs)
    low_cumsum = np.cumsum(low_table_probs)
    
    for i in range(n):
        # 先決定使用高表還是低表
        r = np.random.random()
        use_high_table = r < high_prob
        
        if use_high_table:
            # 根據權重選擇高表中的一張
            r2 = np.random.random()
            table_idx = 0
            for j in range(len(high_cumsum)):
                if r2 <= high_cumsum[j]:
                    table_idx = j
                    break
            rdwild_values = high_randomwild_values
            rdwild_weights = high_randomwild_weights
        else:
            # 根據權重選擇低表中的一張
            r2 = np.random.random()
            table_idx = 7  # 低表從索引7開始
            for j in range(len(low_cumsum)):
                if r2 <= low_cumsum[j]:
                    table_idx = 7 + j
                    break
            rdwild_values = low_randomwild_values
            rdwild_weights = low_randomwild_weights
        
        # 使用選中的表格
        initial_board = sample_sequences_weighted_numba(
            table_symbol_weights[table_idx], 
            table_symbol_reels[table_idx], 4
        ).astype(np.int32)
        
        total_score, final_board = point_numba(
            table_symbol_weights[table_idx], 
            table_symbol_reels[table_idx], 
            initial_board,
            linkpoint, 
            rdwild_values, 
            rdwild_weights
        )
        
        total_scores[i] = total_score
        
        # 檢查最終版面C1數量
        c1_count = np.sum(final_board == 2)
        if c1_count >= 3:
            c1_trigger_count += 1
    
    return total_scores, c1_trigger_count

# 包裝函數以支持原有接口
def freegame(n, trigger_c1_count=3, freeGameSurface=None, configs=None,
             freeGameHighSurface=None, linkpoint=None,
             freeGameHighSymbolWeight=None, freeGameLowSymbolWeight=None,
             freeGameSymbolHighA=None, freeGameSymbolHighK=None,
             freeGameSymbolHighQ=None, freeGameSymbolHighJ=None,
             freeGameSymbolLow=None,
             freeGameHighRandomwildA=None, freeGameHighRandomwildK=None,
             freeGameHighRandomwildQ=None, freeGameHighRandomwildJ=None,
             freeGameLowRandomwild=None):
    """
    增強版 freegame 函數 - 支援擴展的高表符號選擇
    
    現在支援：
    - 場次配置：11種 [(0,10), (1,9), ..., (10,0)]
    - 高表符號選擇：5種
      * [1,1,1,1] - 原本的平均選擇
      * [1,0,0,0] - 只用 A 符號
      * [0,1,0,0] - 只用 K 符號  
      * [0,0,1,0] - 只用 Q 符號
      * [0,0,0,1] - 只用 J 符號
    """
    # 預設值處理
    if freeGameSurface is None:
        # 11種場次配置的預設權重（原本的設定）
        freeGameSurface = globals().get('freeGameSurface', [1, 1, 1, 1])[2:3] if 'freeGameSurface' in globals() else [1, 1, 1, 1]
    
    if configs is None:
        # 11種場次配置：從 (0,10) 到 (10,0)
        configs = np.array([(0, 10), (1, 9), (2, 8), (3, 7), (4, 6), 
                          (5, 5), (6, 4), (7, 3), (8, 2), (9, 1), (10, 0)], dtype=np.int32)
    
    if freeGameHighSurface is None:
        # 5×11 大矩陣預設值：只有平均選擇+(3,7)配置有權重
        default_matrix = np.array([
            [0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0.],  # 平均選擇
            [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],  # 純A選擇  
            [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],  # 純K選擇
            [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.],  # 純Q選擇
            [0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]   # 純J選擇
        ])
        freeGameHighSurface =  default_matrix
    
    if linkpoint is None:
        linkpoint = globals().get('linkpoint', np.ones((8,3), dtype=np.float64))
    
    # 準備數據
    config_probs = np.array(freeGameSurface, dtype=np.float64)
    config_probs = config_probs / np.sum(config_probs)
    
    # 擴展高表符號選擇邏輯
    # 檢查 freeGameHighSurface 的形狀
    freeGameHighSurface = np.array(freeGameHighSurface)
    
    if len(freeGameHighSurface.shape) == 1:
        # 1D 格式：對所有場次配置使用相同的符號選擇權重
        if freeGameHighSurface.shape[0] == 4:
            # 舊格式：只有 [1,1,1,1] 表示 A,K,Q,J 的權重
            high_surface_probs = np.array(freeGameHighSurface, dtype=np.float64)
            high_surface_probs = high_surface_probs / np.sum(high_surface_probs)
            use_extended_format = False
            symbol_selection_probs = None
        elif freeGameHighSurface.shape[0] == 5:
            # 新格式：5種選擇 [平均, 純A, 純K, 純Q, 純J]
            symbol_selection_probs = np.array(freeGameHighSurface, dtype=np.float64)
            symbol_selection_probs = symbol_selection_probs / np.sum(symbol_selection_probs)
            use_extended_format = True
            high_surface_probs = None
        else:
            raise ValueError(f"freeGameHighSurface 1D 格式長度應為 4 或 5，收到 {freeGameHighSurface.shape[0]}")
    
    elif len(freeGameHighSurface.shape) == 2:
        # 2D 格式：檢查是否為大矩陣直接抽取格式
        if freeGameHighSurface.shape == (5, 11):
            # 大矩陣格式 (5, 11)：直接從 55 格中抽取
            # 每格代表一種 (符號類型, 場次配置) 組合
            print("使用大矩陣直接抽取模式 (5×11=55格)")
            
            # 將矩陣拉平成 55 個選項
            flat_probs = freeGameHighSurface.flatten()
            flat_probs = flat_probs / np.sum(flat_probs) if np.sum(flat_probs) > 0 else np.ones(55) / 55
            
            use_extended_format = True
            use_matrix_format = False
            use_flat_format = True
            flat_selection_probs = flat_probs
            symbol_selection_probs = None
            high_surface_probs = None
            
        elif freeGameHighSurface.shape == (11, 5):
            # 標準矩陣格式 (11, 5)：每種場次配置有獨立的符號選擇權重
            if freeGameHighSurface.shape[0] != len(configs):
                raise ValueError(f"freeGameHighSurface 第一維應等於 configs 數量 {len(configs)}，收到 {freeGameHighSurface.shape[0]}")
            
            # 正規化每一列的權重
            symbol_selection_probs_matrix = np.zeros_like(freeGameHighSurface, dtype=np.float64)
            for i in range(freeGameHighSurface.shape[0]):
                row_sum = np.sum(freeGameHighSurface[i])
                if row_sum > 0:
                    symbol_selection_probs_matrix[i] = freeGameHighSurface[i] / row_sum
                else:
                    # 如果某列全為 0，設置為平均權重
                    symbol_selection_probs_matrix[i] = [0.2, 0.2, 0.2, 0.2, 0.2]
            
            use_extended_format = True
            use_matrix_format = True
            use_flat_format = False
            symbol_selection_probs = symbol_selection_probs_matrix
            high_surface_probs = None
            
        else:
            raise ValueError(f"freeGameHighSurface 2D 格式應為 (5,11) 或 (11,5)，收到 {freeGameHighSurface.shape}")
        
    else:
        raise ValueError(f"freeGameHighSurface 維度應為 1 或 2，收到 {len(freeGameHighSurface.shape)}")
    
    # 標記格式類型
    if 'use_matrix_format' not in locals():
        use_matrix_format = False
    if 'use_flat_format' not in locals():
        use_flat_format = False
    
    # 處理符號參數預設值
    if freeGameSymbolHighA is None:
        freeGameSymbolHighA = globals().get('freeGameSymbolHighA', np.zeros((5, 64), dtype=np.int32))
    if freeGameSymbolHighK is None:
        freeGameSymbolHighK = globals().get('freeGameSymbolHighK', np.zeros((5, 64), dtype=np.int32))
    if freeGameSymbolHighQ is None:
        freeGameSymbolHighQ = globals().get('freeGameSymbolHighQ', np.zeros((5, 64), dtype=np.int32))
    if freeGameSymbolHighJ is None:
        freeGameSymbolHighJ = globals().get('freeGameSymbolHighJ', np.zeros((5, 64), dtype=np.int32))
    
    # 高表符號數據
    high_symbol_reels = [
        freeGameSymbolHighA,
        freeGameSymbolHighK,
        freeGameSymbolHighQ,
        freeGameSymbolHighJ
    ]
    
    # 處理參數預設值
    if freeGameHighRandomwildA is None:
        freeGameHighRandomwildA = globals().get('freeGameHighRandomwildA', [[0], [1]])
    if freeGameHighRandomwildK is None:
        freeGameHighRandomwildK = globals().get('freeGameHighRandomwildK', [[0], [1]])
    if freeGameHighRandomwildQ is None:
        freeGameHighRandomwildQ = globals().get('freeGameHighRandomwildQ', [[0], [1]])
    if freeGameHighRandomwildJ is None:
        freeGameHighRandomwildJ = globals().get('freeGameHighRandomwildJ', [[0], [1]])
    
    high_randomwilds = [
        (np.array(freeGameHighRandomwildA[0], dtype=np.float64),
         np.array(freeGameHighRandomwildA[1], dtype=np.float64)),
        (np.array(freeGameHighRandomwildK[0], dtype=np.float64),
         np.array(freeGameHighRandomwildK[1], dtype=np.float64)),
        (np.array(freeGameHighRandomwildQ[0], dtype=np.float64),
         np.array(freeGameHighRandomwildQ[1], dtype=np.float64)),
        (np.array(freeGameHighRandomwildJ[0], dtype=np.float64),
         np.array(freeGameHighRandomwildJ[1], dtype=np.float64))
    ]
    
    # 處理其他參數的預設值
    if freeGameLowSymbolWeight is None:
        freeGameLowSymbolWeight = globals().get('freeGameLowSymbolWeight', np.ones((5, 64), dtype=np.float64))
    if freeGameSymbolLow is None:
        freeGameSymbolLow = globals().get('freeGameSymbolLow', np.zeros((5, 64), dtype=np.int32))
    if freeGameLowRandomwild is None:
        freeGameLowRandomwild = globals().get('freeGameLowRandomwild', [[0], [1]])
    if freeGameHighSymbolWeight is None:
        freeGameHighSymbolWeight = globals().get('freeGameHighSymbolWeight', np.ones((5, 64), dtype=np.float64))
    
    # 低表數據
    low_symbol_weight = freeGameLowSymbolWeight
    low_symbol_reel = freeGameSymbolLow
    low_randomwild = (
        np.array(freeGameLowRandomwild[0], dtype=np.float64),
        np.array(freeGameLowRandomwild[1], dtype=np.float64)
    )
    
    high_symbol_weight = freeGameHighSymbolWeight
    
    # 調用增強版的 freegame_numba
    if use_extended_format:
        if use_flat_format:
            # 使用大矩陣直接抽取版本
            total_scores, spin_counts = freegame_numba_flat(
                n, configs, flat_selection_probs, high_symbol_weight, 
                high_symbol_reels, high_randomwilds, low_symbol_weight, 
                low_symbol_reel, low_randomwild, linkpoint
            )
        elif use_matrix_format:
            # 使用標準矩陣版本 freegame_numba
            total_scores, spin_counts = freegame_numba_matrix(
                n, configs, config_probs, symbol_selection_probs, high_symbol_weight, 
                high_symbol_reels, high_randomwilds, low_symbol_weight, 
                low_symbol_reel, low_randomwild, linkpoint
            )
        else:
            # 使用擴展版本（統一符號選擇）
            total_scores, spin_counts = freegame_numba_extended(
                n, configs, config_probs, symbol_selection_probs, high_symbol_weight, 
                high_symbol_reels, high_randomwilds, low_symbol_weight, 
                low_symbol_reel, low_randomwild, linkpoint
            )
    else:
        total_scores, spin_counts = freegame_numba(
            n, configs, config_probs, None, high_surface_probs,
            high_symbol_weight, high_symbol_reels, high_randomwilds,
            low_symbol_weight, low_symbol_reel, low_randomwild,
            linkpoint
        )
    
    return total_scores, spin_counts

def basegame(n, baseGameSurface=None, 
             # 高表參數 (7張表)
             table_high_probs=None, baseGameHighSymbolWeights=None, baseGameSymbolHighs=None, baseGameHighRandomwilds=None,
             # 低表參數 (7張表)  
             table_low_probs=None, baseGameLowSymbolWeights=None, baseGameSymbolLows=None, baseGameLowRandomwilds=None,
             # 共用參數
             linkpoint=None):
    """
    基本遊戲函數 - 支援 14 張表 (7張高表 + 7張低表)
    
    Args:
        n: 模擬次數
        baseGameSurface: [high_weight, low_weight] 決定選高表或低表的權重
        table_high_probs: 7張高表的權重 [high1, high2, ..., high7]
        table_low_probs: 7張低表的權重 [low1, low2, ..., low7]
        baseGameHighSymbolWeights: 7張高表的符號權重 (7, 5, 64)
        baseGameSymbolHighs: 7張高表的符號內容 (7, 5, 64)
        baseGameHighRandomwilds: 7張高表的隨機野牌設定 (7, 2, wild_count)
        baseGameLowSymbolWeights: 7張低表的符號權重 (7, 5, 64)
        baseGameSymbolLows: 7張低表的符號內容 (7, 5, 64)
        baseGameLowRandomwilds: 7張低表的隨機野牌設定 (7, 2, wild_count)
        linkpoint: 分數表
    
    Returns:
        (total_scores, c1_trigger_count)
    """
    # 處理參數預設值
    if baseGameSurface is None:
        baseGameSurface = globals().get('baseGameSurface', [1, 4])
    
    if table_high_probs is None:
        # 預設高表權重：平均分配
        table_high_probs = [1.0/7] * 7
    
    if table_low_probs is None:
        # 預設低表權重：平均分配
        table_low_probs = [1.0/7] * 7
    
    # 正規化高低表內部權重
    table_high_probs = np.array(table_high_probs, dtype=np.float64)
    table_high_probs = table_high_probs / np.sum(table_high_probs)
    
    table_low_probs = np.array(table_low_probs, dtype=np.float64)
    table_low_probs = table_low_probs / np.sum(table_low_probs)
    
    # 結合 baseGameSurface 和各表權重
    high_surface_weight = baseGameSurface[0] / sum(baseGameSurface)
    low_surface_weight = baseGameSurface[1] / sum(baseGameSurface)
    
    # 計算最終的 14 張表權重
    table_probs = []
    # 高表權重 = 高表面權重 × 各高表內部權重
    for prob in table_high_probs:
        table_probs.append(high_surface_weight * prob)
    # 低表權重 = 低表面權重 × 各低表內部權重
    for prob in table_low_probs:
        table_probs.append(low_surface_weight * prob)
    
    if linkpoint is None:
        linkpoint = globals().get('linkpoint', np.ones((8,3), dtype=np.float64))
    
    # 處理高表參數
    if baseGameHighSymbolWeights is None:
        default_high_weight = globals().get('baseGameHighSymbolWeight', np.ones((5, 64), dtype=np.float64))
        baseGameHighSymbolWeights = np.stack([default_high_weight] * 7)
    
    if baseGameSymbolHighs is None:
        default_high_symbol = globals().get('baseGameSymbolHigh', np.zeros((5, 64), dtype=np.int32))
        baseGameSymbolHighs = np.stack([default_high_symbol] * 7)
    
    if baseGameHighRandomwilds is None:
        default_high_wild = globals().get('baseGameHighRandomwild', [[0], [1]])
        baseGameHighRandomwilds = np.array([default_high_wild.copy() for _ in range(7)])
    
    # 處理低表參數
    if baseGameLowSymbolWeights is None:
        default_low_weight = globals().get('baseGameLowSymbolWeight', np.ones((5, 64), dtype=np.float64))
        baseGameLowSymbolWeights = np.stack([default_low_weight] * 7)
    
    if baseGameSymbolLows is None:
        default_low_symbol = globals().get('baseGameSymbolLow', np.zeros((5, 64), dtype=np.int32))
        baseGameSymbolLows = np.stack([default_low_symbol] * 7)
    
    if baseGameLowRandomwilds is None:
        default_low_wild = globals().get('baseGameLowRandomwild', [[0], [1]])
        baseGameLowRandomwilds = np.array([default_low_wild.copy() for _ in range(7)])
    
    # 合併所有表格數據
    all_symbol_weights = np.vstack([baseGameHighSymbolWeights, baseGameLowSymbolWeights])
    all_symbol_reels = np.vstack([baseGameSymbolHighs, baseGameSymbolLows])
    
    # 處理高低表 Randomwild 數據 - 使用全局設定
    high_randomwild_values = np.array(globals().get('baseGameHighRandomwild', [[0], [1]])[0], dtype=np.float64)
    high_randomwild_weights = np.array(globals().get('baseGameHighRandomwild', [[0], [1]])[1], dtype=np.float64)
    low_randomwild_values = np.array(globals().get('baseGameLowRandomwild', [[0], [1]])[0], dtype=np.float64)
    low_randomwild_weights = np.array(globals().get('baseGameLowRandomwild', [[0], [1]])[1], dtype=np.float64)
    
    surface_probs = np.array(baseGameSurface, dtype=np.float64)
    
    total_scores, c1_trigger_count = basegame_numba(
        n, surface_probs, all_symbol_weights, all_symbol_reels, 
        high_randomwild_values, high_randomwild_weights,
        low_randomwild_values, low_randomwild_weights, 
        table_high_probs, table_low_probs, linkpoint
    )
    
    return total_scores, c1_trigger_count

# 多線程加速函數


def fullgame(n, 
             # Base Game 參數 - 新架構
             baseGameSurface=None, 
             # 高表參數 (7張表)
             table_high_probs=None, baseGameHighSymbolWeights=None, baseGameSymbolHighs=None, baseGameHighRandomwilds=None,
             # 低表參數 (7張表)  
             table_low_probs=None, baseGameLowSymbolWeights=None, baseGameSymbolLows=None, baseGameLowRandomwilds=None,
             # 舊接口兼容參數
             baseGameHighSymbolWeight=None, baseGameSymbolHigh=None, baseGameHighRandomwild=None, 
             baseGameLowSymbolWeight=None, baseGameSymbolLow=None, baseGameLowRandomwild=None,
             # Free Game 參數
             trigger_c1_count=3, freeGameSurface=None, configs=None,
             freeGameHighSurface=None, freeGameHighSymbolWeight=None, freeGameLowSymbolWeight=None,
             freeGameSymbolHighA=None, freeGameSymbolHighK=None, freeGameSymbolHighQ=None, 
             freeGameSymbolHighJ=None, freeGameSymbolLow=None,
             freeGameHighRandomwildA=None, freeGameHighRandomwildK=None,
             freeGameHighRandomwildQ=None, freeGameHighRandomwildJ=None,
             freeGameLowRandomwild=None,
             # 共用參數
             linkpoint=None):
    """
    完整遊戲模擬函數 - 支援新14張表架構
    
    Args:
        n: 模擬的 base game 場次
        
        # 新架構參數
        baseGameSurface: [high_weight, low_weight] 決定選高表或低表的權重
        table_high_probs: 7張高表的權重 [high1, high2, ..., high7]
        table_low_probs: 7張低表的權重 [low1, low2, ..., low7]
        baseGameHighSymbolWeights: 7張高表的符號權重 (7, 5, 64)
        baseGameSymbolHighs: 7張高表的符號內容 (7, 5, 64)
        baseGameHighRandomwilds: 7張高表的隨機野牌設定 (7, 2, wild_count)
        baseGameLowSymbolWeights: 7張低表的符號權重 (7, 5, 64)
        baseGameSymbolLows: 7張低表的符號內容 (7, 5, 64)
        baseGameLowRandomwilds: 7張低表的隨機野牌設定 (7, 2, wild_count)
        
        # 舊接口兼容（如果提供，會自動轉換為7張表）
        baseGameHighSymbolWeight, baseGameSymbolHigh, baseGameHighRandomwild: 高表舊參數
        baseGameLowSymbolWeight, baseGameSymbolLow, baseGameLowRandomwild: 低表舊參數
        
        其他參數: Free Game 相關參數
    
    Returns:
        dict: {
            'total_scores': 每場的總分數 (base + free if triggered),
            'freegame_triggered': 觸發 free game 的總次數,
            'trigger_rate': 觸發率 (%),
            'avg_total': 平均總分
        }
    """
    # 處理參數預設值
    if baseGameSurface is None:
        baseGameSurface = globals().get('baseGameSurface', [1, 4])
    if linkpoint is None:
        linkpoint = globals().get('linkpoint', np.ones((8,3), dtype=np.float64))
    if configs is None:
        configs = globals().get('configs', np.array([[(1, 9), (4, 6), (5, 5), (6, 4)]], dtype=np.int32))
    
    # 兼容舊接口：如果提供了舊參數但沒有新參數，自動轉換
    if baseGameHighSymbolWeights is None and baseGameHighSymbolWeight is not None:
        baseGameHighSymbolWeights = np.stack([baseGameHighSymbolWeight] * 7)
    if baseGameSymbolHighs is None and baseGameSymbolHigh is not None:
        baseGameSymbolHighs = np.stack([baseGameSymbolHigh] * 7)
    if baseGameHighRandomwilds is None and baseGameHighRandomwild is not None:
        baseGameHighRandomwilds = np.array([baseGameHighRandomwild.copy() for _ in range(7)])
    if baseGameLowSymbolWeights is None and baseGameLowSymbolWeight is not None:
        baseGameLowSymbolWeights = np.stack([baseGameLowSymbolWeight] * 7)
    if baseGameSymbolLows is None and baseGameSymbolLow is not None:
        baseGameSymbolLows = np.stack([baseGameSymbolLow] * 7)
    if baseGameLowRandomwilds is None and baseGameLowRandomwild is not None:
        baseGameLowRandomwilds = np.array([baseGameLowRandomwild.copy() for _ in range(7)])
    
    # 執行 n 場 Base Game，使用新架構
    base_scores, total_c1_triggers = basegame(n, 
                                            baseGameSurface=baseGameSurface,
                                            table_high_probs=table_high_probs,
                                            baseGameHighSymbolWeights=baseGameHighSymbolWeights,
                                            baseGameSymbolHighs=baseGameSymbolHighs,
                                            baseGameHighRandomwilds=baseGameHighRandomwilds,
                                            table_low_probs=table_low_probs,
                                            baseGameLowSymbolWeights=baseGameLowSymbolWeights,
                                            baseGameSymbolLows=baseGameSymbolLows,
                                            baseGameLowRandomwilds=baseGameLowRandomwilds,
                                            linkpoint=linkpoint)
    
    # 初始化結果
    total_scores = base_scores.copy()  # 先複製 base game 分數
    freegame_triggered = total_c1_triggers  # 使用 basegame 返回的觸發次數
    
    # 如果有觸發 Free Game，執行對應次數的 Free Game
    if freegame_triggered > 0:
        # 執行等量的 Free Game
        free_scores, _ = freegame(freegame_triggered, trigger_c1_count=trigger_c1_count,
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
        
        # 找出哪些 base game 觸發了 free game，並加上對應的 free game 分數
        # 簡化處理：假設觸發是隨機分佈的
        triggered_indices = np.random.choice(n, freegame_triggered, replace=False)
        for i, idx in enumerate(triggered_indices):
            total_scores[idx] += free_scores[i]
    
    # 計算統計
    trigger_rate = freegame_triggered / n * 100
    avg_total = np.mean(total_scores)
    
    return {
        'total_scores': total_scores,
        'freegame_triggered': freegame_triggered,
        'trigger_rate': trigger_rate,
        'avg_total': avg_total
    }
# %%
#yb版
basegame(1, baseGameSurface=baseGameSurface)
freegame(1, trigger_c1_count=3,freeGameHighSurface=np.array([[ 0.,  0.,  0.,  1.,  0.,  0.,  0.,  0.,  0.,  0., 0.],
       [0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
       [0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
       [0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],[0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.]]),)
#buy feature
freegame(10000,freeGameHighSurface=np.array([[ 0.,  0.,  0.,  0.,  11.,  79.,  10.,  0.,  0.,  0., 0.],
       [0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
       [0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
       [0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],[0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.]])) 
# %%
#jl版
basegame(1, baseGameSurface=[baseGameSurface1[1],baseGameSurface1[0]], 
             # 高表參數 (7張表)
             table_high_probs=table_high_probs, baseGameHighSymbolWeights=None, baseGameSymbolHighs=np.stack([baseGameSymbolLow,baseGameSymbolHigh,freeGameSymbolLow,freeGameSymbolHighAK,freeGameSymbolHighQJ,freeGameSymbolHighM,freeGameSymbolHighMM]), baseGameHighRandomwilds=None,
             # 低表參數 (7張表)     
             table_low_probs=table_low_probs, baseGameLowSymbolWeights=None, baseGameSymbolLows=np.stack([baseGameSymbolLow,baseGameSymbolHigh,freeGameSymbolLow,freeGameSymbolHighAK,freeGameSymbolHighQJ,freeGameSymbolHighM,freeGameSymbolHighMM]), baseGameLowRandomwilds=None,
             # 共用參數
             linkpoint=linkpoint)
freegame(1, trigger_c1_count=3, freeGameSurface=freeGameSurface[3], configs=None,
             freeGameHighSurface=np.array([[ 0.,  10.,  10.,  10.,  9.,  0.,  0.,  0.,  0.,  0., 0.],
       [0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
       [0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],
       [0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.],[0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.,  0.]]), linkpoint=linkpoint,
             freeGameHighSymbolWeight=freeGameHighSymbolWeight, freeGameLowSymbolWeight=freeGameLowSymbolWeight,
             freeGameSymbolHighA=freeGameSymbolHighAK, freeGameSymbolHighK=freeGameSymbolHighQJ,
             freeGameSymbolHighQ=freeGameSymbolHighM, freeGameSymbolHighJ=freeGameSymbolHighMM,
             freeGameSymbolLow=freeGameSymbolLow,
             freeGameHighRandomwildA=freeGameHighRandomwildAK, freeGameHighRandomwildK=freeGameHighRandomwildQJ,
             freeGameHighRandomwildQ=freeGameHighRandomwildM, freeGameHighRandomwildJ=freeGameHighRandomwildMM,
             freeGameLowRandomwild=freeGameLowRandomwild)
#buy feature
freegame(1, trigger_c1_count=3, freeGameSurface=freeGameSurface[3], configs=None,
             freeGameHighSurface=np.vstack([np.zeros(11), buyjl.reshape(-1, 11)]), linkpoint=linkpoint,
             freeGameHighSymbolWeight=freeGameHighSymbolWeight, freeGameLowSymbolWeight=freeGameLowSymbolWeight,
             freeGameSymbolHighA=freeGameSymbolHighAK, freeGameSymbolHighK=freeGameSymbolHighQJ,
             freeGameSymbolHighQ=freeGameSymbolHighM, freeGameSymbolHighJ=freeGameSymbolHighMM,
             freeGameSymbolLow=freeGameSymbolLow,
             freeGameHighRandomwildA=freeGameHighRandomwildAK, freeGameHighRandomwildK=freeGameHighRandomwildQJ,
             freeGameHighRandomwildQ=freeGameHighRandomwildM, freeGameHighRandomwildJ=freeGameHighRandomwildMM,
             freeGameLowRandomwild=freeGameLowRandomwild)

# %%

# %%

# %%
