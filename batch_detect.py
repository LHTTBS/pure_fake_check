#!/usr/bin/env python3
"""
批量新闻检测脚本
用法: python batch_detect.py 输入文件.csv 输出文件.csv
"""

import sys
import os
import pandas as pd

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from detector import FakeNewsDetector
from utils import save_results_to_csv

def main():
    """主函数"""
    if len(sys.argv) < 3:
        print("用法: python batch_detect.py 输入文件.csv 输出文件.csv")
        print("输入文件格式: 包含'text'列的CSV文件")
        return
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    # 读取输入文件
    try:
        df = pd.read_csv(input_file)
        if 'text' not in df.columns:
            print("错误: 输入文件必须包含'text'列")
            return
    except Exception as e:
        print(f"读取文件错误: {e}")
        return
    
    # 初始化检测器
    print("初始化检测器...")
    detector = FakeNewsDetector(
        model_path="outputest_enhanced_dmint_model.pth",
        bert_path="models/chinese-roberta-wwm-ext"
    )
    
    # 批量检测
    results = []
    total_news = len(df)
    
    print(f"开始检测 {total_news} 条新闻...")
    
    for index, row in df.iterrows():
        try:
            text = str(row['text'])
            news_id = str(row.get('id', f'news_{index}'))
            
            print(f"处理新闻 {index+1}/{total_news}: {text[:50]}...")
            
            result = detector.predict(text, news_id)
            result['news_id'] = news_id
            results.append(result)
            
        except Exception as e:
            print(f"处理新闻 {index+1} 时出错: {e}")
            continue
    
    # 保存结果
    save_results_to_csv(results, output_file)
    
    # 统计信息
    fake_count = sum(1 for r in results if r.get('is_likely_fake', False))
    print(f"\n检测完成!")
    print(f"总新闻数: {len(results)}")
    print(f"疑似虚假新闻: {fake_count} ({fake_count/len(results)*100:.1f}%)")

if __name__ == "__main__":
    main()