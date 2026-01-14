#!/usr/bin/env python3
"""
启动脚本 - PageIndex Streamlit应用

使用方法:
    python run_streamlit.py
    或
    streamlit run streamlit_app.py
"""

import subprocess
import sys
import os
from pathlib import Path

def main():
    """启动Streamlit应用"""
    # 获取当前目录
    current_dir = Path(__file__).parent.absolute()

    # 切换到项目目录
    os.chdir(current_dir)

    print("🚀 启动 PageIndex Streamlit 应用...")
    print(f"📁 工作目录: {current_dir}")
    print("📝 访问地址: http://localhost:8501")
    print("---")

    # 尝试使用streamlit命令
    try:
        # 方式1: 直接使用streamlit命令
        subprocess.run(
            ["streamlit", "run", "streamlit_app.py"],
            check=True
        )
    except FileNotFoundError:
        print("⚠️ 未找到streamlit命令，尝试使用python -m streamlit...")
        try:
            # 方式2: 使用python -m streamlit
            subprocess.run(
                [sys.executable, "-m", "streamlit", "run", "streamlit_app.py"],
                check=True
            )
        except FileNotFoundError:
            print("❌ 未找到Streamlit，请安装:")
            print("   pip install streamlit")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n👋 应用已退出")
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
