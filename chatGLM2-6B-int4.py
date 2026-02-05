import torch
from transformers import AutoTokenizer, AutoModel
import os
import time
import psutil
import gc
from datetime import datetime
import sys
import tty
import termios

def get_gpu_memory_pytorch():
    """使用 PyTorch 内置方法获取 GPU 内存情况"""
    if torch.cuda.is_available():
        used = torch.cuda.memory_allocated() / 1024**2  # MB
        total = torch.cuda.get_device_properties(0).total_memory / 1024**2  # MB
        return {
            'used': used,
            'total': total,
            'free': total - used,
            'utilization': (used / total) * 100
        }
    return None

def clear_memory(model, tokenizer, current_history, history_keep=3):
    """清理内存，保留最近的对话历史"""
    print("🧹 正在清理内存...")
    
    # 清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    # 强制垃圾回收
    gc.collect()
    
    # 限制历史记录长度
    if len(current_history) > history_keep:
        # 返回截断后的历史
        return current_history[-history_keep:]
    
    time.sleep(0.5)
    return current_history

def get_display_width(text):
    """
    获取文本在终端中的显示宽度
    中文字符通常占2个字符宽度，英文字符占1个
    """
    width = 0
    for char in text:
        # 基本判断：如果字符的 Unicode 编码大于 127，认为是中文/宽字符
        if ord(char) > 127:
            width += 2
        else:
            width += 1
    return width

def safe_input(prompt="👤 用户: "):
    """
    安全的用户输入函数，正确处理汉字删除和退格限制
    修复了汉字删除时光标移动过多的问题
    """
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    
    try:
        # 设置终端为原始模式
        tty.setraw(fd)
        
        # 输出提示符
        sys.stdout.write(prompt)
        sys.stdout.flush()
        
        input_buffer = []
        cursor_pos = 0
        
        # 用于跟踪当前行的显示宽度
        line_display_width = 0
        
        while True:
            ch = sys.stdin.read(1)
            
            # 回车键 - 结束输入
            if ch == '\r' or ch == '\n':
                break
            
            # Ctrl+C - 退出
            elif ch == '\x03':
                raise KeyboardInterrupt
            
            # 退格键或删除键
            elif ch == '\x7f' or ch == '\x08':  # Backspace或Delete
                if input_buffer and cursor_pos > 0:
                    # 获取要删除的字符
                    char_to_delete = input_buffer[cursor_pos - 1]
                    
                    # 删除缓冲区中的字符
                    del input_buffer[cursor_pos - 1]
                    cursor_pos -= 1
                    
                    # 获取删除字符的显示宽度
                    char_width = get_display_width(char_to_delete)
                    
                    # 在终端上回退并清除字符
                    # 使用ANSI转义码精确控制光标移动
                    sys.stdout.write('\b' + ' ' * char_width + '\b' * char_width)
                    sys.stdout.flush()
                    
                    # 如果删除的不是最后一个字符，需要重新显示后面的字符
                    if cursor_pos < len(input_buffer):
                        # 获取光标后面的字符
                        remaining_text = ''.join(input_buffer[cursor_pos:])
                        
                        # 先保存当前光标位置，输出剩余文本
                        sys.stdout.write(remaining_text)
                        sys.stdout.flush()
                        
                        # 计算剩余文本的显示宽度
                        remaining_width = get_display_width(remaining_text)
                        
                        # 将光标移回到正确位置
                        sys.stdout.write('\b' * remaining_width)
                        sys.stdout.flush()
            
            # 左箭头键
            elif ch == '\x1b':  # ESC序列开始
                next_ch = sys.stdin.read(1)
                if next_ch == '[':
                    third_ch = sys.stdin.read(1)
                    if third_ch == 'D' and cursor_pos > 0:  # 左箭头
                        # 获取要移动过的字符
                        char_to_move = input_buffer[cursor_pos - 1]
                        # 计算显示宽度
                        char_width = get_display_width(char_to_move)
                        # 移动光标
                        sys.stdout.write('\b' * char_width)
                        sys.stdout.flush()
                        cursor_pos -= 1
                    elif third_ch == 'C' and cursor_pos < len(input_buffer):  # 右箭头
                        # 获取要移动过的字符
                        char_to_move = input_buffer[cursor_pos]
                        # 计算显示宽度
                        char_width = get_display_width(char_to_move)
                        # 移动光标
                        sys.stdout.write('\x1b[' + str(char_width) + 'C')
                        sys.stdout.flush()
                        cursor_pos += 1
            
            # 普通可打印字符（包括中文字符）
            elif ch.isprintable() or ch >= '\x80':  # 包括扩展ASCII和UTF-8字符
                # 插入字符到缓冲区
                input_buffer.insert(cursor_pos, ch)
                cursor_pos += 1
                
                # 计算插入字符的显示宽度
                char_width = get_display_width(ch)
                
                # 显示插入的字符
                sys.stdout.write(ch)
                sys.stdout.flush()
                
                # 如果后面还有字符，重新显示
                if cursor_pos < len(input_buffer):
                    remaining_text = ''.join(input_buffer[cursor_pos:])
                    sys.stdout.write(remaining_text)
                    sys.stdout.flush()
                    
                    # 计算剩余文本的显示宽度
                    remaining_width = get_display_width(remaining_text)
                    
                    # 将光标移回到正确位置
                    sys.stdout.write('\b' * remaining_width)
                    sys.stdout.flush()
    
    finally:
        # 恢复终端设置
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    
    # 输出换行
    sys.stdout.write('\n')
    sys.stdout.flush()
    
    # 返回用户输入的内容
    user_input = ''.join(input_buffer).strip()
    
    # 清理输入，移除可能的控制字符
    import re
    # 移除所有控制字符（除了换行和制表符）
    user_input = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', user_input)
    
    return user_input

def clean_string_for_model(input_str):
    """
    清理字符串，确保不会导致模型报错
    """
    if not isinstance(input_str, str):
        return ""
    
    # 移除所有控制字符和不可打印字符
    import re
    cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', input_str)
    
    # 确保字符串是有效的UTF-8
    try:
        cleaned.encode('utf-8').decode('utf-8')
        return cleaned
    except UnicodeDecodeError:
        # 如果仍然有编码问题，使用错误忽略策略
        return cleaned.encode('utf-8', errors='ignore').decode('utf-8', errors='ignore')

def main():
    """ChatGLM2-6B-int4 智能对话系统"""
    print("=" * 70)
    print("🤖 ChatGLM2-6B-int4 智能对话系统")
    print("=" * 70)
    
    # 1. 系统初始化
    print("\n[1/5] 🔍 系统初始化...")
    model_path = os.path.expanduser("~/.cache/modelscope/hub/models/ZhipuAI/chatglm2-6b-int4")
    print(f"   📁 模型路径: {model_path}")
    
    if not os.path.exists(model_path):
        print("   ❌ 错误: 找不到模型文件")
        return
    
    # 2. 硬件检测
    print("\n[2/5] ⚙️  检测硬件...")
    gpu_info = get_gpu_memory_pytorch()
    if gpu_info:
        print(f"   ✅ GPU: {gpu_info['total']:.1f}MB 可用")
        print(f"      已用: {gpu_info['used']:.1f}MB, 剩余: {gpu_info['free']:.1f}MB")
        device = torch.device("cuda")
    else:
        print("   ⚠️  未检测到GPU，使用CPU模式")
        device = torch.device("cpu")
    
    # 3. 加载模型
    print("\n[3/5] 🚀 加载模型中...")
    print("   这可能需要1-3分钟，请耐心等待...")
    
    try:
        start_time = time.time()
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        if device.type == "cuda":
            model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                device_map="auto",
                max_memory={0: "5GB"},
                low_cpu_mem_usage=True
            ).eval()
        else:
            model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.float32
            ).eval().to(device)
        
        load_time = time.time() - start_time
        print(f"   ✅ 模型加载完成! (耗时: {load_time:.1f}秒)")
        
    except Exception as e:
        print(f"   ❌ 加载失败: {str(e)}")
        return
    
    # 4. 对话系统
    print("\n[4/5] 💬 启动对话系统")
    print("-" * 70)
    print("📋 命令指南:")
    print("  • 直接输入问题开始对话")
    print("  • /clear  - 清空对话历史并释放内存")
    print("  • /mem    - 显示当前内存使用情况")
    print("  • /exit   - 退出程序")
    print("  • /reset  - 重置模型状态")
    print("⚠️  输入提示: 按Backspace删除汉字，支持左右箭头移动光标")
    print("⚠️  修复: 汉字删除时不会多删字符")
    print("-" * 70)
    
    # 初始化历史变量
    history = []
    response_count = 0
    
    while True:
        try:
            # 显示系统状态
            timestamp = datetime.now().strftime("%H:%M:%S")
            gpu_status = get_gpu_memory_pytorch()
            if gpu_status:
                mem_percent = gpu_status['utilization']
                print(f"\n🕐 {timestamp} | 📊 GPU内存: {mem_percent:.1f}% | 💬 对话: {response_count}")
            
            # 获取用户输入 - 使用修复后的输入函数
            try:
                user_input = safe_input()
            except KeyboardInterrupt:
                print("\n\n⏹️  程序已中断")
                break
            except Exception as e:
                print(f"\n⚠️  输入错误: {e}")
                # 使用备用输入方法
                user_input = input("👤 用户: ").strip()
            
            # 清理用户输入，确保不会导致模型错误
            user_input = clean_string_for_model(user_input)
            
            # 处理控制命令
            if user_input.lower() in ['/exit', 'exit', 'quit']:
                print("\n👋 感谢使用，再见！")
                break
                
            elif user_input.lower() in ['/clear', 'clear']:
                history = []
                response_count = 0
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print("✅ 对话历史已清空，内存已释放")
                continue
                
            elif user_input.lower() in ['/mem', 'mem', '/memory']:
                # 显示详细内存信息
                gpu_status = get_gpu_memory_pytorch()
                sys_memory = psutil.virtual_memory()
                
                print("\n" + "="*50)
                print("📊 系统资源监控")
                if gpu_status:
                    print(f"🎮 GPU内存:")
                    print(f"   使用: {gpu_status['used']:.1f}MB / {gpu_status['total']:.1f}MB")
                    print(f"   可用: {gpu_status['free']:.1f}MB")
                    print(f"   使用率: {gpu_status['utilization']:.1f}%")
                print(f"💾 系统内存:")
                print(f"   使用: {sys_memory.used/1e9:.2f}GB / {sys_memory.total/1e9:.2f}GB")
                print(f"   使用率: {sys_memory.percent:.1f}%")
                print("="*50)
                continue
                
            elif user_input.lower() in ['/reset', 'reset']:
                # 重置模型状态
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                print("🔄 重新加载模型中...")
                model = AutoModel.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    max_memory={0: "5GB"}
                ).eval()
                history = []
                response_count = 0
                print("✅ 模型已重置")
                continue
                
            elif not user_input:
                continue
            
            # 检查显存状态，如果接近满载则自动清理
            if device.type == "cuda":
                gpu_status = get_gpu_memory_pytorch()
                if gpu_status and gpu_status['free'] < 500:  # 剩余少于500MB
                    print("⚠️  显存不足，自动清理中...")
                    history = clear_memory(model, tokenizer, history, history_keep=2)
            
            # 生成回复
            print("🤖 ChatGLM2: ", end="", flush=True)
            start_gen = time.time()
            
            try:
                # 调用模型生成回复
                generation_result = model.chat(
                    tokenizer=tokenizer,
                    query=user_input,
                    history=history,
                    max_length=32768,
                    temperature=0.7
                )
                
                # 处理返回值
                if isinstance(generation_result, tuple):
                    if len(generation_result) >= 2:
                        bot_response = generation_result[0]
                        history = generation_result[1]  # 更新历史
                    else:
                        bot_response = generation_result[0]
                        history.append((user_input, bot_response))
                else:
                    bot_response = generation_result
                    history.append((user_input, bot_response))
                
                # 流式输出
                for char in bot_response:
                    print(char, end='', flush=True)
                    time.sleep(0.001)
                print()
                
                gen_time = time.time() - start_gen
                response_count += 1
                
                print(f"\n⏱️  生成耗时: {gen_time:.2f}秒 | 📝 字数: {len(bot_response)}")
                
                # 定期清理内存（每3次对话清理一次）
                if response_count % 3 == 0:
                    history = clear_memory(model, tokenizer, history, history_keep=5)
                    
            except torch.cuda.OutOfMemoryError:
                print("\n💥 GPU显存溢出！正在清理...")
                history = clear_memory(model, tokenizer, history, history_keep=1)
                print("✅ 已清理，请重新输入您的问题")
                continue
                
            except Exception as e:
                print(f"\n⚠️  生成错误: {str(e)}")
                if "CUDA out of memory" in str(e):
                    history = clear_memory(model, tokenizer, history, history_keep=1)
                elif "not a string" in str(e) or "expected string" in str(e):
                    print("⚠️  输入字符串格式问题，已清理输入")
                    # 尝试使用更严格的清理
                    user_input = clean_string_for_model(user_input)
                    print(f"清理后输入: {user_input[:50]}...")
                continue
            
        except KeyboardInterrupt:
            print("\n\n⏹️  程序已中断")
            break

    # 程序结束前清理
    print("\n🧹 清理资源中...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("✅ 清理完成")

if __name__ == "__main__":
    # 检查必要依赖
    try:
        import psutil
    except ImportError:
        print("正在安装系统监控依赖...")
        import subprocess
        subprocess.check_call(["pip", "install", "psutil"])
        import psutil
    
    main()