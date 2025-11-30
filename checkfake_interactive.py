#!/usr/bin/env python3
"""
交互式新闻虚假检测 - 修复模型路径版本
"""

import sys
import os
import glob

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from src.detector import FakeNewsDetector
    from src.utils import print_colored_result
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保所有依赖已安装且文件结构正确")
    sys.exit(1)

def find_model_file():
    """自动查找模型文件"""
    possible_paths = [
        "outputs\best_enhanced_dmint_model.pth",  # 您实际的文件名
        "outputs/fourteen_dmint_model.pth",
        "outputs/*.pth"  # 匹配任何pth文件
    ]
    
    for path in possible_paths:
        if '*' in path:
            # 使用通配符匹配
            files = glob.glob(path)
            if files:
                print(f"找到模型文件: {files[0]}")
                return files[0]  # 返回第一个匹配的文件
        elif os.path.exists(path):
            print(f"找到模型文件: {path}")
            return path
    
    return None

def main():
    """主函数 - 交互式版本"""
    # 查找模型文件
    model_path = find_model_file()
    bert_path = "models/chinese-roberta-wwm-ext"
    
    if not model_path:
        print("❌ 错误: 未找到模型文件")
        print("请检查 outputs/ 目录下是否有 .pth 模型文件")
        print("当前 outputs/ 目录内容:")
        try:
            files = os.listdir("outputs/")
            for file in files:
                print(f"  - {file}")
        except:
            print("  outputs/ 目录不存在或无法访问")
        return
    
    print(f"✅ 使用模型文件: {model_path}")
    
    if not os.path.exists(bert_path):
        print(f"❌ 错误: BERT模型不存在: {bert_path}")
        print("请确保您已经下载了BERT模型")
        return
    
    # 初始化检测器
    print("正在初始化检测器...")
    try:
        detector = FakeNewsDetector(
            model_path=model_path,
            bert_path=bert_path
        )
        print("✅ 检测器初始化成功！")
    except Exception as e:
        print(f"❌ 初始化检测器时出错: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n" + "="*60)
    print("          新闻虚假检测系统 - 交互式版本")
    print("="*60)
    print("使用方法：")
    print("  1. 输入新闻内容后按回车键检测")
    print("  2. 输入 'quit' 或 '退出' 结束程序")
    print("  3. 输入 'help' 查看帮助")
    print("-"*60)
    
    while True:
        print("\n请输入新闻内容:")
        news_text = input("> ").strip()
        
        if news_text.lower() in ['quit', '退出', 'exit']:
            print("感谢使用，再见！")
            break
        elif news_text.lower() in ['help', '帮助']:
            print("\n帮助信息:")
            print("  - 输入新闻内容即可检测其真实性")
            print("  - 系统会分析新闻的立场、意图、公平性和有害性")
            print("  - 红色警告表示疑似虚假新闻")
            print("  - 绿色表示内容较为可信")
            continue
        elif not news_text:
            print("请输入有效的新闻内容")
            continue
        
        print("\n🔍 正在分析新闻...")
        print("-" * 60)
        
        try:
            # 进行检测
            result = detector.predict(news_text)
            
            # 显示结果
            print_colored_result(result)
            
            # 显示详细分析
            detailed_analysis = detector.get_detailed_analysis(result)
            print("\n详细分析报告:")
            print("=" * 50)
            print(detailed_analysis)
            
        except Exception as e:
            print(f"❌ 检测过程中出错: {e}")
            import traceback
            traceback.print_exc()
            print("请尝试重新输入新闻内容")

if __name__ == "__main__":
    main()