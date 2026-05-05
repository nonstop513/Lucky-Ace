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
def basegame_numba(n, surface_probs, high_symbol_weight, high_symbol_reel, high_randomwild,
                   low_symbol_weight, low_symbol_reel, low_randomwild, linkpoint, seed=None):
    """
    Numba加速版本的基本遊戲批量執行
    """
    if seed is not None:
        np.random.seed(seed)
    
    total_scores = np.zeros(n, dtype=np.float64)
    c1_trigger_count = 0  # 計算C1>=3的遊戲場次
    
    for i in range(n):
        # 根據比例選擇高表或低表
        use_high_table = np.random.random() < surface_probs[0]
        
        if use_high_table:
            initial_board = sample_sequences_weighted_numba(
                high_symbol_weight, high_symbol_reel, 4
            ).astype(np.int32)
            total_score, final_board = point_numba(
                high_symbol_weight, high_symbol_reel, initial_board,
                linkpoint, high_randomwild[0], high_randomwild[1]
            )
        else:
            initial_board = sample_sequences_weighted_numba(
                low_symbol_weight, low_symbol_reel, 4
            ).astype(np.int32)
            total_score, final_board = point_numba(
                low_symbol_weight, low_symbol_reel, initial_board,
                linkpoint, low_randomwild[0], low_randomwild[1]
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
    原始接口的包裝函數
    """
    # 預設值處理
    if freeGameSurface is None:
        freeGameSurface = globals().get('freeGameSurface', [1, 1, 1, 1])[2:3] if 'freeGameSurface' in globals() else [1, 1, 1, 1]
    if freeGameHighSurface is None:
        freeGameHighSurface = globals().get('freeGameHighSurface', [1, 1, 1, 1])
    if linkpoint is None:
        linkpoint = globals().get('linkpoint', np.ones((8,3), dtype=np.float64))
    
    # 準備數據
    config_probs = np.array(freeGameSurface, dtype=np.float64)
    config_probs = config_probs / np.sum(config_probs)
    
    high_surface_probs = np.array(freeGameHighSurface, dtype=np.float64)
    high_surface_probs = high_surface_probs / np.sum(high_surface_probs)
    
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
    
    total_scores, spin_counts = freegame_numba(
        n, configs, config_probs, None, high_surface_probs,
        high_symbol_weight, high_symbol_reels, high_randomwilds,
        low_symbol_weight, low_symbol_reel, low_randomwild,
        linkpoint
    )
    
    return total_scores, spin_counts

def basegame(n, baseGameSurface, baseGameHighSymbolWeight=None, baseGameSymbolHigh=None, 
             baseGameHighRandomwild=None, baseGameLowSymbolWeight=None, baseGameSymbolLow=None,
             baseGameLowRandomwild=None, linkpoint=None):
    """
    原始接口的包裝函數 - 修正為優先使用輸入參數
    """
    surface_probs = np.array(baseGameSurface, dtype=np.float64)
    surface_probs = surface_probs / np.sum(surface_probs)
    
    # 處理參數預設值，優先使用輸入參數
    if baseGameHighSymbolWeight is None:
        baseGameHighSymbolWeight = globals().get('baseGameHighSymbolWeight', np.ones((5, 64), dtype=np.float64))
    if baseGameSymbolHigh is None:
        baseGameSymbolHigh = globals().get('baseGameSymbolHigh', np.zeros((5, 64), dtype=np.int32))
    if baseGameHighRandomwild is None:
        baseGameHighRandomwild = globals().get('baseGameHighRandomwild', [[0], [1]])
    if baseGameLowSymbolWeight is None:
        baseGameLowSymbolWeight = globals().get('baseGameLowSymbolWeight', np.ones((5, 64), dtype=np.float64))
    if baseGameSymbolLow is None:
        baseGameSymbolLow = globals().get('baseGameSymbolLow', np.zeros((5, 64), dtype=np.int32))
    if baseGameLowRandomwild is None:
        baseGameLowRandomwild = globals().get('baseGameLowRandomwild', [[0], [1]])
    if linkpoint is None:
        linkpoint = globals().get('linkpoint', np.ones((8,3), dtype=np.float64))
    
    # 使用輸入參數
    high_symbol_weight = baseGameHighSymbolWeight
    high_symbol_reel = baseGameSymbolHigh
    high_randomwild = (
        np.array(baseGameHighRandomwild[0], dtype=np.float64),
        np.array(baseGameHighRandomwild[1], dtype=np.float64)
    )
    
    low_symbol_weight = baseGameLowSymbolWeight
    low_symbol_reel = baseGameSymbolLow
    low_randomwild = (
        np.array(baseGameLowRandomwild[0], dtype=np.float64),
        np.array(baseGameLowRandomwild[1], dtype=np.float64)
    )
    
    total_scores, c1_trigger_count = basegame_numba(
        n, surface_probs, high_symbol_weight, high_symbol_reel, high_randomwild,
        low_symbol_weight, low_symbol_reel, low_randomwild, linkpoint
    )
    
    return total_scores, c1_trigger_count

# 多線程加速函數


def fullgame(n, 
             # Base Game 參數
             baseGameSurface=None, baseGameHighSymbolWeight=None, baseGameSymbolHigh=None,
             baseGameHighRandomwild=None, baseGameLowSymbolWeight=None, baseGameSymbolLow=None,
             baseGameLowRandomwild=None,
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
    完整遊戲模擬函數 - 簡化版，只返回核心統計
    
    Args:
        n: 模擬的 base game 場次
        其他參數: 與 basegame 和 freegame 函數相同
    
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
        baseGameSurface = globals().get('baseGameSurface', [1, 0])
    if linkpoint is None:
        linkpoint = globals().get('linkpoint', np.ones((8,3), dtype=np.float64))
    if configs is None:
        configs = globals().get('configs', np.array([[(1, 9), (4, 6), (5, 5), (6, 4)]], dtype=np.int32))
    
    # 執行 n 場 Base Game，一次性取得所有結果
    base_scores, total_c1_triggers = basegame(n, baseGameSurface, 
                                            baseGameHighSymbolWeight=baseGameHighSymbolWeight,
                                            baseGameSymbolHigh=baseGameSymbolHigh,
                                            baseGameHighRandomwild=baseGameHighRandomwild,
                                            baseGameLowSymbolWeight=baseGameLowSymbolWeight,
                                            baseGameSymbolLow=baseGameSymbolLow,
                                            baseGameLowRandomwild=baseGameLowRandomwild,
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
import numpy as np
import xlwings as xw
interval = np.array([5,6,7,8,9,10,15,20,25,30,35,40,45,50,60,70,80,90,100,120,140,160,180,200,250,300,350,400,450,500,550,600,650,700,750,800,850,900,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000,12000,14000,16000,18000,20000,22000,24000,26000,28000,30000,35000,40000,99999])
interval1 = np.array([0.0001,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1,1.1,1.2,1.3,1.4,1.5,1.6,1.7,1.8,1.9,2,2.2,2.4,2.6,2.8,3,3.2,3.4,3.6,3.8,4,4.5,5,5.5,6,6.5,7,7.5,8,8.5,9,9.5,10,15,20,25,30,35,40,45,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190,200,220,240,260,280,300,320,340,360,380,400,425,450,475,500,550,600,650,700,750,800,850,900,950,1000,1200,1400,1600,1800,2000,2200,2400,2600,2800,3000,3500,4000,4500,5000,6000,7000,8000,9000,10000,15000,20000,25000,30000,40000,50000,75000,100000,999999,9999999])

file_path = r'.\JHS1038 (金埃及).xlsx' 
app = xw.App(visible=True)  # 啟用 Excel 應用程式視窗
app.api.Application.AutomationSecurity = 1
workbook = app.books.open(file_path, read_only=False) 
workbook.app.calculate()
worksheet = workbook.sheets['工作表3']  
# 將平均值填入E2
#%%
# 定義配置範圍
configs_list = []
for i in range(11):  # 從(0,10)到(10,0)
    configs_list.append([(i, 10-i), (4, 6), (5, 5), (6, 4)])

freeGameHighSurface_list = [
    [1., 0., 0., 0.],  # 只使用A符號
    [0., 1., 0., 0.],  # 只使用K符號  
    [0., 0., 1., 0.],  # 只使用Q符號
    [0., 0., 0., 1.]   # 只使用J符號
]

print(f"總共要測試 {len(configs_list)} × {len(freeGameHighSurface_list)} = {len(configs_list) * len(freeGameHighSurface_list)} 種組合")

# 執行迴圈
current_column = 5  # 從E列開始 (Excel中E列是第5列)

for surface_idx, freeGameHighSurface_array in enumerate(freeGameHighSurface_list):
    for config_idx, configs in enumerate(configs_list):
        print(f"正在執行組合 {surface_idx+1}-{config_idx+1}: freeGameHighSurface={freeGameHighSurface_array}, configs={configs[0]}")
        
        # 執行模擬
        a = freegame(100000, trigger_c1_count=3, 
                    freeGameSurface=freeGameSurface[2], 
                    configs=np.array(configs, dtype=np.int32),
                    freeGameHighSurface=np.array(freeGameHighSurface_array), 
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
        
        # 計算平均分數並寫入第2行
        avg_score = np.mean(a[0])/100
        if current_column <= 26:  # A-Z
            cell_address = f"{chr(ord('A') + current_column - 1)}2"
        else:  # AA, AB, AC, ... AV
            first_char = chr(ord('A') + (current_column - 27) // 26)
            second_char = chr(ord('A') + (current_column - 27) % 26)
            cell_address = f"{first_char}{second_char}2"
        
        worksheet.range(cell_address).value = avg_score
        
        # 計算分佈並寫入第4行開始
        result = np.bincount(np.digitize(a[0]/100, interval), minlength=len(interval))/100000
        
        if current_column <= 26:  # A-Z
            start_cell_address = f"{chr(ord('A') + current_column - 1)}4"
        else:  # AA, AB, AC, ... AV
            first_char = chr(ord('A') + (current_column - 27) // 26)
            second_char = chr(ord('A') + (current_column - 27) % 26)
            start_cell_address = f"{first_char}{second_char}4"
            
        start_cell = worksheet.range(start_cell_address)
        start_cell.value = [[item] for item in result]
        
        print(f"完成，平均分數: {avg_score:.4f}，寫入列: {cell_address[:-1]}")
        
        current_column += 1

print("所有模擬完成！")
print(f"結果已寫入Excel的第{5}列到第{current_column-1}列")
# %%
import xlwings as xw
import numpy as np
from scipy.optimize import minimize

# 1. 開啟 Excel 並讀取數據
wb = xw.Book('JHS1038 (金埃及).xlsx')
ws = wb.sheets['工作表3']  # 指定工作表名稱
dd = np.array(ws.range('E4:Z44').value)
# 2. 讀入資料區間
data = np.array(ws.range('E4:Z44').value)   # (41,11)
target = np.array(ws.range('C4:C44').value) # (41,)

# 3. 轉置向量格式：每一條向量為一列
vectors = data.T    # 變成 shape (11,41)，每列一條向量

# 4. 定義損失函數
def weighted_loss(w):
    weighted_sum = np.dot(w, vectors)      # shape: (41,)
    return np.sum((weighted_sum - target) ** 2)

# 5. 設定約束與初始值
constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
bounds = [(0, 1)] * vectors.shape[0]
w0 = [1/vectors.shape[0]] * vectors.shape[0]

# 6. 執行最小化
res = minimize(weighted_loss, w0, bounds=bounds, constraints=constraints)
ws.range('E3:Z3').value = res.x

# %%
a=fullgame(1000000, 
             # Base Game 參數
             baseGameSurface=[0, 1], baseGameHighSymbolWeight=baseGameHighSymbolWeight, baseGameSymbolHigh=baseGameSymbolLow,
             baseGameHighRandomwild=baseGameHighRandomwild, baseGameLowSymbolWeight=baseGameLowSymbolWeight, baseGameSymbolLow=baseGameSymbolLow,
             baseGameLowRandomwild=baseGameLowRandomwild,
             # Free Game 參數
             trigger_c1_count=3, freeGameSurface=np.array(
       [1., 1., 1., 0.9]), configs=[(1, 9), (2, 8), (3, 7), (4, 6)],
             freeGameHighSurface=freeGameHighSurface, 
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
             freeGameLowRandomwild=freeGameLowRandomwild,
             # 共用參數
             linkpoint=linkpoint)
# %%
file_path = r'.\JHS1038 (金埃及).xlsx' 
app = xw.App(visible=True)  # 啟用 Excel 應用程式視窗
app.api.Application.AutomationSecurity = 1
workbook = app.books.open(file_path, read_only=False) 
workbook.app.calculate()
worksheet = workbook.sheets['工作表1']
#%%
interval1 = np.array([0.0001,1,2,3,4,5,6,7,8,9,10,15,20,25,30,35,40,45,50,60,70,80,90,100,120,140,160,180,200,250,300,350,400,450,500,550,600,650,700,750,800,850,900,1000,2000,3000,4000,5000,6000,7000,8000,9000,10000,12000,14000,16000,18000,20000,22000,24000,26000,28000,30000,35000,40000,99999])
result = np.bincount(np.digitize(a["total_scores"]/100, interval1), minlength=len(interval1))/1000000
worksheet.range('C4').value = np.array(result).reshape(-1, 1)
worksheet.range('C3').value = np.mean(a["total_scores"])/100
# %%
ws = workbook.sheets['工作表1']
dd = np.array(ws.range('C4:P53').value)
# 2. 讀入資料區間
data = np.array(ws.range('C8:P30').value)   # (41,11)
target = np.array(ws.range('B8:B30').value) # (41,)

# 3. 轉置向量格式：每一條向量為一列
vectors = data.T    # 變成 shape (11,41)，每列一條向量

# 4. 定義損失函數
def weighted_loss(w):
    weighted_sum = np.dot(w, vectors)      # shape: (41,)
    return np.sum((weighted_sum - target) ** 2)

# 5. 設定約束與初始值
constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
bounds = [(0, 1)] * vectors.shape[0]
w0 = [1/vectors.shape[0]] * vectors.shape[0]

# 6. 執行最小化
res = minimize(weighted_loss, w0, bounds=bounds, constraints=constraints)
y_hat = dd @ res.x   # shape (41,)
ws.range('C2:P2').value = res.x
# %%
