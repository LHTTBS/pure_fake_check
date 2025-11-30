#!/usr/bin/env python3
"""
单条新闻虚假检测脚本
用法: python checkfakeone.py "新闻文本"
"""

import sys
import os

# 添加src目录到Python路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from detector import FakeNewsDetector
from utils import print_colored_result

def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("用法: python checkfakeone.py \"新闻文本\"")
        print("示例: python checkfakeone.py \"惊人发现！这种食物能治愈癌症！\"")
        return
    
    # 获取新闻文本
    news_text = sys.argv[1]
    
    # 初始化检测器
    detector = FakeNewsDetector(
        model_path="outputest_enhanced_dmint_model.pth",
        bert_path="models/chinese-roberta-wwm-ext"
    )
    
    print("正在分析新闻...")
    print(f"新闻内容: {news_text}")
    print("-" * 60)
    
    # 进行检测
    result = detector.predict(news_text)
    
    # 显示结果
    print_colored_result(result)
    
    # 显示详细分析
    detailed_analysis = detector.get_detailed_analysis(result)
    print("\n详细分析报告:")
    print("=" * 50)
    print(detailed_analysis)

if __name__ == "__main__":
    main()