#!/usr/bin/env python3
"""
调试模型文件内容
"""

import torch
import os

def debug_model_file():
    model_path = "outputs/best_enhanced_dmint_model.pth"
    
    if not os.path.exists(model_path):
        print(f"模型文件不存在: {model_path}")
        return
    
    print(f"检查模型文件: {model_path}")
    print(f"文件大小: {os.path.getsize(model_path) / 1024 / 1024:.2f} MB")
    
    try:
        # 加载检查点
        checkpoint = torch.load(model_path, map_location='cpu')
        
        print("\n检查点类型:", type(checkpoint))
        
        if isinstance(checkpoint, dict):
            print("\n检查点包含的键:")
            for key in checkpoint.keys():
                value = checkpoint[key]
                print(f"  {key}: {type(value)}")
                
                # 如果是张量或状态字典，显示形状信息
                if hasattr(value, 'keys'):
                    if hasattr(value, '__len__'):
                        print(f"    包含 {len(value)} 个元素")
                elif hasattr(value, 'shape'):
                    print(f"    形状: {value.shape}")
                elif hasattr(value, '__len__') and not isinstance(value, str):
                    print(f"    长度: {len(value)}")
                    
        else:
            print("检查点不是字典，直接显示类型信息:")
            print(f"  类型: {type(checkpoint)}")
            if hasattr(checkpoint, '__len__'):
                print(f"  长度: {len(checkpoint)}")
                
    except Exception as e:
        print(f"加载模型文件时出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_model_file()