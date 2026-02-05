import sys
import subprocess
import pkg_resources
import platform

def check_package(package_name, version_attr='__version__'):
    """检查包是否安装并获取版本"""
    try:
        # 处理特殊包名
        if package_name == "protobuf":
            # protobuf需要特殊处理，导入名是google.protobuf
            try:
                # 先尝试通过pkg_resources获取版本
                version = pkg_resources.get_distribution(package_name).version
                return True, version
            except:
                # 再尝试导入google.protobuf
                import google.protobuf
                return True, "版本未知 (包已导入)"
        
        # 正常包检查
        module = __import__(package_name)
        if hasattr(module, version_attr):
            version = getattr(module, version_attr)
            if callable(version):
                version = version()
            return True, str(version)
        else:
            # 尝试其他方式获取版本
            try:
                version = pkg_resources.get_distribution(package_name).version
                return True, version
            except:
                return True, "版本未知 (包已导入)"
    except ImportError:
        return False, None

def check_cuda():
    """检查CUDA和cuDNN相关信息"""
    cuda_info = {"CUDA可用": False, "CUDA版本": None, "cuDNN版本": None}
    
    try:
        import torch
        cuda_info["CUDA可用"] = torch.cuda.is_available()
        if cuda_info["CUDA可用"]:
            cuda_info["CUDA版本"] = torch.version.cuda
            
        # 尝试获取cuDNN版本（可能不可用）
        try:
            if hasattr(torch.backends.cudnn, 'version'):
                cuda_info["cuDNN版本"] = str(torch.backends.cudnn.version())
        except:
            pass
            
    except ImportError:
        pass
    
    return cuda_info

def check_system_info():
    """检查系统信息"""
    return {
        "操作系统": platform.system(),
        "操作系统版本": platform.version(),
        "Python版本": platform.python_version(),
        "处理器": platform.processor()
    }

def check_protobuf_compatibility():
    """检查protobuf版本兼容性"""
    try:
        protobuf_version = pkg_resources.get_distribution("protobuf").version
        
        # 检查是否为4.x版本（不兼容版本）
        if protobuf_version.startswith('4'):
            return False, f"protobuf=={protobuf_version} (不兼容，需要降级到3.x版本)"
        else:
            return True, f"protobuf=={protobuf_version}"
    except:
        return None, "无法获取protobuf版本"

def check_chardet_version():
    """检查chardet版本"""
    try:
        chardet_version = pkg_resources.get_distribution("chardet").version
        return f"chardet=={chardet_version}"
    except:
        # 尝试导入方式
        try:
            import chardet
            return "chardet (版本未知)"
        except:
            return "chardet未安装"

def analyze_environment(installed_packages, missing_packages, cuda_info, protobuf_status, chardet_status):
    """分析环境并提供诊断结果"""
    
    issues = []
    warnings = []
    suggestions = []
    
    # 1. 检查缺失的核心包
    core_required = ["torch", "transformers", "accelerate"]
    missing_core = [pkg for pkg in core_required if pkg in missing_packages]
    
    if missing_core:
        issues.append(f"缺失核心依赖包: {', '.join(missing_core)}")
        suggestions.append(f"安装核心依赖: pip install {' '.join(missing_core)}")
    
    # 2. 检查protobuf兼容性
    if protobuf_status[0] is False:
        issues.append(f"protobuf版本兼容性问题: {protobuf_status[1]}")
        suggestions.append("降级protobuf: pip install protobuf==3.20.0")
    elif protobuf_status[0] is None and "protobuf" in dict(installed_packages):
        warnings.append("无法验证protobuf版本兼容性")
    
    # 3. 检查chardet
    if "chardet" not in dict(installed_packages) and "chardet" not in missing_packages:
        # 检查是否以其他方式检测到chardet
        if chardet_status and "未安装" not in chardet_status:
            warnings.append(f"chardet检测异常: {chardet_status}")
    
    # 4. 检查CUDA状态
    if cuda_info["CUDA可用"]:
        if cuda_info["CUDA版本"]:
            try:
                import torch
                # 检查torch是否支持当前CUDA版本
                torch_cuda = torch.version.cuda
                if torch_cuda and torch_cuda != cuda_info["CUDA版本"]:
                    warnings.append(f"PyTorch编译的CUDA版本({torch_cuda})与系统CUDA版本可能不匹配")
            except:
                pass
    else:
        # 检查是否安装了torch但没有GPU支持
        if "torch" in dict(installed_packages):
            warnings.append("PyTorch未检测到CUDA支持，如需GPU加速请安装CUDA版本")
            suggestions.append("安装PyTorch GPU版本: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
    
    # 5. 检查transformers版本
    transformers_version = dict(installed_packages).get("transformers")
    if transformers_version:
        # 建议使用4.30.2或4.40.0版本
        try:
            from packaging import version
            v = version.parse(transformers_version)
            if v < version.parse("4.30.0"):
                warnings.append(f"transformers版本{transformers_version}可能过低，建议升级到4.30.2或更高")
                suggestions.append("升级transformers: pip install transformers>=4.30.2")
        except:
            pass
    
    # 6. 检查Python版本
    python_version = platform.python_version()
    if python_version.startswith("3.7"):
        warnings.append("Python 3.7已接近生命周期结束，建议升级到3.8+")
        suggestions.append("考虑升级Python到3.8或更高版本")
    
    return issues, warnings, suggestions

def main():
    print("=" * 60)
    print("ChatGLM2依赖环境检查")
    print("=" * 60)
    
    # 检查系统信息
    system_info = check_system_info()
    print(f"\n📋 系统信息:")
    for key, value in system_info.items():
        print(f"  {key}: {value}")
    
    # 检查CUDA信息
    cuda_info = check_cuda()
    print(f"\n⚡ CUDA信息:")
    for key, value in cuda_info.items():
        print(f"  {key}: {value}")
    
    # 核心依赖包列表（根据搜索结果整理）
    core_packages = [
        # 深度学习框架
        ("torch", "__version__", "2.0+"),
        
        # Transformers库
        ("transformers", "__version__", "4.30.2或4.40.0"),
        
        # HuggingFace相关
        ("huggingface_hub", "__version__", "0.20.2"),
        
        # 模型运行核心
        ("accelerate", "__version__", "0.31.0"),
        
        # 工具库
        ("numpy", "__version__", "1.20+"),
        ("tqdm", "__version__", ""),
        
        # protobuf和chardet - 特别关注
        ("protobuf", "__version__", "3.20.0 (不要使用4.x版本)"),
        ("chardet", "__version__", ""),
        
        # Web界面相关
        ("gradio", "__version__", ""),
        ("streamlit", "__version__", ""),
        
        # API部署相关
        ("fastapi", "__version__", ""),
        ("uvicorn", "__version__", ""),
        ("pydantic", "__version__", ""),
        
        # 其他实用工具
        ("requests", "__version__", ""),
        ("sentencepiece", "__version__", ""),
        ("scipy", "__version__", ""),
        ("safetensors", "__version__", ""),
    ]
    
    print(f"\n📦 核心依赖包检查:")
    print("-" * 60)
    
    installed_packages = []
    missing_packages = []
    
    for package_name, version_attr, recommended in core_packages:
        installed, version = check_package(package_name, version_attr)
        
        if installed:
            status = "✅ 已安装"
            version_info = f"版本: {version}"
            if recommended:
                # 对于protobuf特别标注
                if package_name == "protobuf":
                    if version and version.startswith('4'):
                        status = "⚠️  已安装"
                        version_info = f"版本: {version} (不兼容，需要3.x版本)"
                    else:
                        version_info = f"版本: {version} (推荐: {recommended})"
                else:
                    version_info = f"版本: {version} (推荐: {recommended})"
            installed_packages.append((package_name, version))
            print(f"{status:20} {package_name:25} {version_info}")
        else:
            status = "❌ 未安装"
            missing_packages.append(package_name)
            rec_info = f"(推荐: {recommended})" if recommended else ""
            print(f"{status:20} {package_name:25} {rec_info}")
    
    # 检查protobuf兼容性
    protobuf_status = check_protobuf_compatibility()
    
    # 检查chardet版本
    chardet_status = check_chardet_version()
    
    # 如果检测到chardet但未在列表中显示，添加信息
    if "chardet" not in dict(installed_packages) and "chardet" not in missing_packages and "未安装" not in chardet_status:
        print(f"{'✅ 已安装':20} {'chardet':25} {chardet_status}")
        installed_packages.append(("chardet", chardet_status))
    
    # 生成requirements.txt
    if installed_packages:
        try:
            with open("chatglm2_requirements.txt", "w", encoding="utf-8") as f:
                f.write(f"# ChatGLM2环境依赖 (生成时间: {system_info['操作系统']} {system_info['操作系统版本']})\n")
                f.write(f"# Python版本: {system_info['Python版本']}\n")
                if cuda_info["CUDA可用"]:
                    f.write(f"# CUDA可用: {cuda_info['CUDA可用']}, CUDA版本: {cuda_info['CUDA版本']}\n")
                f.write("\n")
                
                for package, version in installed_packages:
                    if version and "==" in version:
                        f.write(f"{version}\n")
                    else:
                        f.write(f"{package}=={version}\n" if version else f"{package}\n")
            
            print(f"\n💾 已生成依赖文件: chatglm2_requirements.txt")
        except Exception as e:
            print(f"\n⚠️  无法生成依赖文件: {e}")
    
    # 分析环境并提供诊断
    print(f"\n" + "=" * 60)
    print("🔍 环境诊断结果:")
    print("-" * 60)
    
    issues, warnings, suggestions = analyze_environment(
        installed_packages, missing_packages, cuda_info, protobuf_status, chardet_status
    )
    
    # 显示问题
    if issues:
        print("\n❌ 发现以下问题:")
        for issue in issues:
            print(f"  • {issue}")
    
    # 显示警告
    if warnings:
        print("\n⚠️  需要注意的警告:")
        for warning in warnings:
            print(f"  • {warning}")
    
    # 显示建议
    if suggestions:
        print("\n💡 改进建议:")
        for i, suggestion in enumerate(suggestions, 1):
            print(f"  {i}. {suggestion}")
    
    # 总体结论
    print(f"\n" + "=" * 60)
    print("📊 总体结论:")
    
    if not issues and not warnings:
        print("✅ 环境检查通过！当前环境适合运行ChatGLM2。")
        print("   您可以开始使用ChatGLM2模型了。")
    elif issues:
        print("❌ 环境存在严重问题，需要修复后才能正常运行ChatGLM2。")
        print("   请按照上述建议修复问题。")
    else:
        print("⚠️  环境基本可用，但存在一些需要注意的问题。")
        print("   建议按照上述建议优化环境，以获得更好的体验。")
    
    # 提供快速修复命令
    if missing_packages:
        print(f"\n🔧 快速安装缺失包:")
        print(f"   pip install {' '.join(missing_packages)}")
    
    # protobuf特定修复
    if protobuf_status[0] is False:
        print(f"\n🔄 protobuf降级:")
        print("   pip install protobuf==3.20.0")
    
    print(f"\n💡 提示: 重新运行此脚本检查环境修复情况。")

if __name__ == "__main__":
    main()