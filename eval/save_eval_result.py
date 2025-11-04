# 评估结果保存模块
# 每次评估后，调用本方法独立保存一次完整结果，便于后续溯源和复现
import os
import numpy as np
import datetime
import json

def save_eval_result(eval_results, epoch, result_dir='results'):
    os.makedirs(result_dir, exist_ok=True)
    # 文件名格式：eval_epoch10_20240528_1012.json
    now = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = os.path.join(result_dir, f'eval_epoch{epoch+1}_{now}.json')
    # 为适应numpy，结果先转list后导出
    processed = [ {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                   for k, v in record.items() }
                 for record in eval_results]
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(processed, f, indent=2, ensure_ascii=False)

