#!/usr/bin/env python3
"""
从文件读取新闻进行批量检测
"""

import sys
import os
import json

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from src.detector import FakeNewsDetector
    from src.utils import print_colored_result, save_results_to_csv
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保所有依赖已安装且文件结构正确")
    sys.exit(1)

def detect_from_file(input_file, output_file=None):
    """从文件读取新闻进行检测"""
    # 初始化检测器
    model_path = "outputest_enhanced_dmint_model.pth"
    bert_path = "models/chinese-roberta-wwm-ext"
    
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        return
    
    if not os.path.exists(bert_path):
        print(f"错误: BERT模型不存在: {bert_path}")
        return
    
    print("正在初始化检测器...")
    detector = FakeNewsDetector(model_path, bert_path)
    
    # 读取输入文件
    if input_file.endswith('.json'):
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        news_list = data.get('news', [])
    elif input_file.endswith('.txt'):
        with open(input_file, 'r', encoding='utf-8') as f:
            news_list = [{'text': line.strip(), 'id': f'news_{i+1}'} 
                        for i, line in enumerate(f) if line.strip()]
    else:
        print("不支持的文件格式，请使用 .json 或 .txt 文件")
        return
    
    print(f"找到 {len(news_list)} 条新闻，开始检测...")
    
    # 批量检测
    results = []
    for i, news_item in enumerate(news_list):
        text = news_item.get('text', '')
        news_id = news_item.get('id', f'news_{i+1}')
        
        print(f"检测进度: {i+1}/{len(news_list)}")
        result = detector.predict(text, news_id)
        result['news_id'] = news_id
        results.append(result)
        
        # 显示单条结果
        print_colored_result(result)
        print("-" * 60)
    
    # 保存结果
    if output_file:
        save_results_to_csv(results, output_file)
    
    # 统计信息
    fake_count = sum(1 for r in results if r.get('is_likely_fake', False))
    print(f"\n检测完成!")
    print(f"总新闻数: {len(results)}")
    print(f"疑似虚假新闻: {fake_count} ({fake_count/len(results)*100:.1f}%)")
    
    return results

def main():
    """主函数"""
    print("新闻虚假检测系统 - 文件版本")
    print("="*50)
    
    # 检查输入文件
    input_file = "news_to_check.txt"  # 默认文件
    
    if not os.path.exists(input_file):
        # 创建示例文件
        sample_news = [
            "震惊！研究发现每天吃这个水果可以延长寿命20年，专家强烈推荐！",
            "政府发布最新经济数据，显示GDP稳定增长。",
            "独家爆料：某知名品牌产品含有致命成分，监管部门已介入调查。",
            "今日股市平稳运行，投资者信心持续恢复。"
        ]
        
        with open(input_file, 'w', encoding='utf-8') as f:
            for news in sample_news:
                f.write(news + '\n')
        
        print(f"已创建示例文件: {input_file}")
        print("您可以在该文件中添加要检测的新闻，每行一条")
    
    print(f"将检测文件: {input_file}")
    
    # 进行检测
    output_file = "detection_results.csv"
    results = detect_from_file(input_file, output_file)
    
    print(f"\n结果已保存到: {output_file}")

if __name__ == "__main__":
    main()