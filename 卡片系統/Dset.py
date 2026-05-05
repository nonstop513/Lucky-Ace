#%%
import xlwings as xw
import re
import os

def extract_basegame_multipliers(txt_file_path):
    """從txt檔案中提取BaseGame倍數資料"""
    multipliers = []
    counts = []
    pay_values = []
    
    try:
        with open(txt_file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # 尋找BaseGame倍數區塊
        basegame_section = re.search(r'=======================BaseGame 倍數=======================================\n(.*?)(?===)', content, re.DOTALL)
        
        if basegame_section:
            lines = basegame_section.group(1).strip().split('\n')
            
            for line in lines:
                # 匹配BaseGame倍數行的格式
                # BaseGame 00 = 82191946 (沒有Pay值)
                # BaseGame 0x = 15668444, Pay = 2874745575, ...
                match = re.match(r'BaseGame (\d+x?|00) = (\d+)(?:, Pay = (\d+))?', line)
                if match:
                    multiplier = match.group(1)  # 倍數 (如: 00, 0x, 1x, 2x...)
                    count = int(match.group(2))  # 次數 (如: 82191946, 15668444...)
                    pay = match.group(3) if match.group(3) else "0"  # Pay值，如果沒有則為0
                    
                    multipliers.append(multiplier)
                    counts.append(count)
                    pay_values.append(int(pay))
        
        # 第一個Pay值設為0（BaseGame 00沒有Pay值）
        if pay_values and multipliers[0] == "00":
            pay_values[0] = 0
            
    except Exception as e:
        print(f"讀取檔案時發生錯誤: {e}")
    
    return multipliers, counts, pay_values

def extract_freegame_multipliers(txt_file_path):
    """從txt檔案中提取整場FreeGame倍數資料"""
    multipliers = []
    counts = []
    pay_values = []
    
    try:
        with open(txt_file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # 尋找整場FreeGame倍數區塊
        freegame_section = re.search(r'=======================整場FreeGame 倍數=======================================\n(.*?)(?===)', content, re.DOTALL)
        
        if freegame_section:
            lines = freegame_section.group(1).strip().split('\n')
            
            for line in lines:
                # 匹配FreeGame倍數行的格式
                # FreeGame 00 = 174954 (沒有Pay值)
                # FreeGame 0x = 1516, Pay = 47532700
                match = re.match(r'FreeGame (\d+x?|00) = (\d+)(?:, Pay = (\d+))?', line)
                if match:
                    multiplier = match.group(1)  # 倍數 (如: 00, 0x, 1x, 2x...)
                    count = int(match.group(2))  # 次數
                    pay = match.group(3) if match.group(3) else "0"  # Pay值，如果沒有則為0
                    
                    multipliers.append(multiplier)
                    counts.append(count)
                    pay_values.append(int(pay))
        
        # 第一個Pay值設為0（FreeGame 00沒有Pay值）
        if pay_values and multipliers[0] == "00":
            pay_values[0] = 0
            
    except Exception as e:
        print(f"讀取FreeGame檔案時發生錯誤: {e}")
    
    return multipliers, counts, pay_values

def extract_freegame_info(txt_file_path):
    """從txt檔案中提取Freegame Count和FG's Base Pay資料"""
    freegame_count = 0
    fg_base_pay = 0
    
    try:
        with open(txt_file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # 尋找Freegame Count
        freegame_count_match = re.search(r'Freegame Count:\s*=\s*(\d+)', content)
        if freegame_count_match:
            freegame_count = int(freegame_count_match.group(1))
        
        # 尋找FG's Base Pay
        fg_base_pay_match = re.search(r"FG's Base Pay:\s*=\s*(\d+)", content)
        if fg_base_pay_match:
            fg_base_pay = int(fg_base_pay_match.group(1))
            
    except Exception as e:
        print(f"讀取Freegame資訊時發生錯誤: {e}")
    
    return freegame_count, fg_base_pay
#%%
def write_to_excel(bg_data_file1, fg_data_file1, bg_data_file2, fg_data_file2, fg_info_file1, fg_info_file2, excel_file_path):
    """將兩個檔案的BaseGame和FreeGame資料寫入Excel的Card頁面"""
    try:
        # 開啟Excel檔案
        if os.path.exists(excel_file_path):
            wb = xw.Book(excel_file_path)
        else:
            print(f"Excel檔案不存在: {excel_file_path}")
            return
        
        # 選擇Card工作表
        if 'Card' in [ws.name for ws in wb.sheets]:
            ws = wb.sheets['Card']
        else:
            print("找不到'Card'工作表")
            return
        
        # 解包資料
        bg_multipliers1, bg_counts1, bg_pay_values1 = bg_data_file1
        fg_multipliers1, fg_counts1, fg_pay_values1 = fg_data_file1
        bg_multipliers2, bg_counts2, bg_pay_values2 = bg_data_file2
        fg_multipliers2, fg_counts2, fg_pay_values2 = fg_data_file2
        freegame_count1, fg_base_pay1 = fg_info_file1
        freegame_count2, fg_base_pay2 = fg_info_file2
        
        # 寫入Freegame Count和FG's Base Pay到第57行
        #ws.range('C57').value = freegame_count1  # 檔案1的Freegame Count
        #ws.range('D57').value = freegame_count2  # 檔案2的Freegame Count
        #ws.range('F57').value = fg_base_pay1     # 檔案1的FG's Base Pay
        #ws.range('G57').value = fg_base_pay2     # 檔案2的FG's Base Pay
        
        # 寫入BaseGame資料 (從第5行開始)
        # 檔案1的次數 -> C5開始向下填入
        #if bg_counts1:
        #    ws.range(f'C5:C{4+len(bg_counts1)}').value = [[count] for count in bg_counts1]
        
        # 檔案2的次數 -> D5開始向下填入
        #if bg_counts2:
        #    ws.range(f'D5:D{4+len(bg_counts2)}').value = [[count] for count in bg_counts2]
        
        # 檔案1的Pay值 -> F5開始向下填入
        #if bg_pay_values1:
        #    ws.range(f'F5:F{4+len(bg_pay_values1)}').value = [[pay] for pay in bg_pay_values1]
        
        # 檔案2的Pay值 -> G5開始向下填入
        #if bg_pay_values2:
        #    ws.range(f'G5:G{4+len(bg_pay_values2)}').value = [[pay] for pay in bg_pay_values2]
        
        # 寫入FreeGame資料 (從第65行開始)
        # 檔案1的次數 -> C65開始向下填入
        #if fg_counts1:
        #    ws.range(f'D64:D{63+len(fg_counts1)}').value = [[count] for count in fg_counts1]
        
        # 檔案2的次數 -> D65開始向下填入
        if fg_counts2:
            ws.range(f'C194:C{193+len(fg_counts2)}').value = [[count] for count in fg_counts2]
        
        # 檔案1的Pay值 -> F65開始向下填入
        #if fg_pay_values1:
        #    ws.range(f'G64:G{63+len(fg_pay_values1)}').value = [[pay] for pay in fg_pay_values1]
        
        # 檔案2的Pay值 -> G65開始向下填入
        if fg_pay_values2:
            ws.range(f'F194:F{193+len(fg_pay_values2)}').value = [[pay] for pay in fg_pay_values2]
        
        # 儲存檔案
        wb.save()
        
        print(f"資料已成功寫入 {excel_file_path} 的 Card 頁面")
        print(f"BaseGame - 檔案1: {len(bg_counts1)} 筆, 檔案2: {len(bg_counts2)} 筆")
        print(f"FreeGame - 檔案1: {len(fg_counts1)} 筆, 檔案2: {len(fg_counts2)} 筆")
        
    except Exception as e:
        print(f"寫入Excel時發生錯誤: {e}")

def main():
    # 設定檔案路徑
    txt_file = r"d:\IGame\金埃及\卡片系統\Lucky_low.txt"
    txt1_file = r"d:\IGame\金埃及\卡片系統\Lucky_SB.txt"
    excel_file = r"d:\IGame\金埃及\卡片系統\H016193.xlsx"
    
    # 提取第一個檔案的資料
    bg_data_file1 = extract_basegame_multipliers(txt_file)
    fg_data_file1 = extract_freegame_multipliers(txt_file)
    fg_info_file1 = extract_freegame_info(txt_file)
    
    # 提取第二個檔案的資料
    bg_data_file2 = extract_basegame_multipliers(txt1_file)
    fg_data_file2 = extract_freegame_multipliers(txt1_file)
    fg_info_file2 = extract_freegame_info(txt1_file)
    
    # 顯示提取的資料摘要
    bg_multipliers1, bg_counts1, bg_pay_values1 = bg_data_file1
    fg_multipliers1, fg_counts1, fg_pay_values1 = fg_data_file1
    bg_multipliers2, bg_counts2, bg_pay_values2 = bg_data_file2
    fg_multipliers2, fg_counts2, fg_pay_values2 = fg_data_file2
    freegame_count1, fg_base_pay1 = fg_info_file1
    freegame_count2, fg_base_pay2 = fg_info_file2
    
    if bg_multipliers1:
        print(f"檔案1 - 提取到 {len(bg_multipliers1)} 筆BaseGame倍數資料")
        print(f"檔案1 - 提取到 {len(fg_multipliers1)} 筆FreeGame倍數資料")
        print(f"檔案1 - Freegame Count: {freegame_count1}, FG's Base Pay: {fg_base_pay1}")
    else:
        print("檔案1 - 未找到BaseGame倍數資料")
    
    if bg_multipliers2:
        print(f"檔案2 - 提取到 {len(bg_multipliers2)} 筆BaseGame倍數資料")
        print(f"檔案2 - 提取到 {len(fg_multipliers2)} 筆FreeGame倍數資料")
        print(f"檔案2 - Freegame Count: {freegame_count2}, FG's Base Pay: {fg_base_pay2}")
    else:
        print("檔案2 - 未找到BaseGame倍數資料")
        
    # 寫入Excel（將兩個檔案的資料按指定位置寫入）
    write_to_excel(bg_data_file1, fg_data_file1, bg_data_file2, fg_data_file2, fg_info_file1, fg_info_file2, excel_file)

if __name__ == "__main__":
    main()

# %%
