#!/usr/bin/env python3
"""
ChatGLM2-6B API服务器
修复了FastAPI生命周期事件处理问题
"""

import torch
from transformers import AutoTokenizer, AutoModel
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import os
import time
import psutil
import gc
import logging
from datetime import datetime
import uvicorn
import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import sys
from contextlib import asynccontextmanager

# ==================== 配置和初始化 ====================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('chatglm2_api.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# 全局变量
model = None
tokenizer = None
device = None
model_loaded = False
model_lock = Lock()
conversation_cache = {}
cache_lock = Lock()
executor = ThreadPoolExecutor(max_workers=4)

# ==================== 工具函数 ====================
def get_gpu_memory_pytorch():
    """获取GPU内存情况"""
    if torch.cuda.is_available():
        try:
            used = torch.cuda.memory_allocated() / 1024**2  # MB
            reserved = torch.cuda.memory_reserved() / 1024**2  # MB
            total = torch.cuda.get_device_properties(0).total_memory / 1024**2  # MB
            free = total - used
            
            return {
                'used': used,
                'reserved': reserved,
                'total': total,
                'free': free,
                'utilization': (used / total) * 100 if total > 0 else 0
            }
        except Exception as e:
            logger.error(f"获取GPU内存失败: {e}")
    return None

def get_system_memory():
    """获取系统内存"""
    mem = psutil.virtual_memory()
    return {
        'total': mem.total / 1024**3,  # GB
        'available': mem.available / 1024**3,  # GB
        'used': mem.used / 1024**3,  # GB
        'percent': mem.percent
    }

def load_model():
    """加载ChatGLM2模型"""
    global model, tokenizer, device, model_loaded
    
    if model_loaded:
        logger.info("模型已加载，跳过重复加载")
        return True
    
    start_time = time.time()
    
    try:
        # 设置模型路径
        model_path = os.path.expanduser("~/.cache/modelscope/hub/models/ZhipuAI/chatglm2-6b-int4")
        
        if not os.path.exists(model_path):
            # 尝试其他可能的路径
            possible_paths = [
                "/home/ai/models/chatglm2-6b-int4",
                "/root/models/chatglm2-6b-int4",
                "./chatglm2-6b-int4"
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
        
        if not os.path.exists(model_path):
            logger.error(f"找不到模型文件，请检查路径: {model_path}")
            return False
        
        logger.info(f"正在从 {model_path} 加载模型...")
        
        # 加载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        # 检查GPU可用性
        if torch.cuda.is_available():
            device = torch.device("cuda")
            logger.info(f"检测到GPU: {torch.cuda.get_device_name(0)}")
            
            # 加载模型到GPU
            model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True
            ).eval()
        else:
            device = torch.device("cpu")
            logger.info("未检测到GPU，使用CPU模式")
            
            # 加载模型到CPU
            model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.float32
            ).eval().to(device)
        
        load_time = time.time() - start_time
        model_loaded = True
        
        logger.info(f"✅ 模型加载成功！耗时: {load_time:.2f}秒")
        
        # 打印模型信息
        logger.info(f"模型设备: {device}")
        if device.type == "cuda":
            gpu_info = get_gpu_memory_pytorch()
            if gpu_info:
                logger.info(f"GPU内存使用: {gpu_info['used']:.1f}MB / {gpu_info['total']:.1f}MB")
        
        return True
        
    except Exception as e:
        logger.error(f"模型加载失败: {str(e)}")
        import traceback
        traceback.print_exc()
        model_loaded = False
        return False

def clear_memory():
    """清理内存"""
    logger.info("正在清理内存...")
    
    # 清理GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    # 强制垃圾回收
    gc.collect()
    
    time.sleep(0.5)
    logger.info("内存清理完成")

# ==================== 数据模型 ====================
class ChatRequest(BaseModel):
    """聊天请求模型"""
    prompt: str
    history: Optional[List[List[str]]] = None
    max_length: Optional[int] = 8192
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.8
    stream: Optional[bool] = False
    session_id: Optional[str] = None

class ChatResponse(BaseModel):
    """聊天响应模型"""
    response: str
    history: List[List[str]]
    time_cost: float
    token_count: Optional[int] = None
    session_id: Optional[str] = None

class ModelInfo(BaseModel):
    """模型信息响应模型"""
    model_name: str
    model_path: str
    device: str
    max_length: int
    loaded: bool
    load_time: Optional[float] = None

class HealthCheck(BaseModel):
    """健康检查响应模型"""
    status: str
    timestamp: str
    model_loaded: bool
    gpu_available: bool
    gpu_memory: Optional[Dict[str, float]] = None
    system_memory: Dict[str, float]

# ==================== 应用生命周期 ====================
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    应用生命周期管理器
    """
    # 启动时加载模型
    logger.info("🚀 ChatGLM2 API服务启动中...")
    success = load_model()
    if not success:
        logger.error("模型加载失败，API服务可能无法正常工作")
    
    yield  # 应用运行
    
    # 关闭时清理资源
    logger.info("🛑 正在关闭API服务...")
    clear_memory()
    executor.shutdown(wait=True)
    logger.info("✅ 服务关闭完成")

# ==================== 创建FastAPI应用 ====================
app = FastAPI(
    title="ChatGLM2-6B API服务",
    description="基于ChatGLM2-6B-int4模型的API接口服务",
    version="1.0.0",
    lifespan=lifespan
)

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 生产环境应限制为特定域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== API端点 ====================
@app.get("/", tags=["根路径"])
async def root():
    """根路径，返回服务信息"""
    return {
        "service": "ChatGLM2-6B API服务",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "/docs": "API文档 (Swagger UI)",
            "/redoc": "API文档 (ReDoc)",
            "/health": "健康检查",
            "/info": "模型信息",
            "/chat": "聊天接口 (POST)",
            "/clear_cache/{session_id}": "清理会话缓存 (DELETE)"
        }
    }

@app.get("/health", response_model=HealthCheck, tags=["监控"])
async def health_check():
    """健康检查端点"""
    gpu_info = get_gpu_memory_pytorch()
    sys_memory = get_system_memory()
    
    return HealthCheck(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        model_loaded=model_loaded,
        gpu_available=torch.cuda.is_available(),
        gpu_memory=gpu_info,
        system_memory=sys_memory
    )

@app.get("/info", response_model=ModelInfo, tags=["模型"])
async def model_info():
    """获取模型信息"""
    model_path = os.path.expanduser("~/.cache/modelscope/hub/models/ZhipuAI/chatglm2-6b-int4")
    
    return ModelInfo(
        model_name="chatglm2-6b-int4",
        model_path=model_path,
        device=str(device) if device else "unknown",
        max_length=8192,
        loaded=model_loaded,
        load_time=None
    )

def get_cached_history(session_id: str) -> List[List[str]]:
    """从缓存获取对话历史"""
    with cache_lock:
        return conversation_cache.get(session_id, [])

def save_history_to_cache(session_id: str, history: List[List[str]]):
    """保存对话历史到缓存"""
    with cache_lock:
        # 限制历史记录长度，避免缓存过大
        if len(history) > 20:
            history = history[-20:]
        conversation_cache[session_id] = history

def generate_response_sync(prompt: str, history: List[List[str]], max_length: int, 
                          temperature: float, top_p: float) -> tuple:
    """同步生成响应"""
    with model_lock:  # 使用锁确保线程安全
        try:
            start_time = time.time()
            
            # 调用模型生成回复
            response, updated_history = model.chat(
                tokenizer=tokenizer,
                query=prompt,
                history=history,
                max_length=max_length,
                temperature=temperature,
                top_p=top_p
            )
            
            time_cost = time.time() - start_time
            
            # 估算token数量（近似值）
            token_count = len(tokenizer.encode(response)) if response else 0
            
            return response, updated_history, time_cost, token_count
            
        except torch.cuda.OutOfMemoryError:
            logger.error("GPU显存不足")
            clear_memory()
            raise HTTPException(status_code=500, detail="GPU显存不足，已清理内存")
        except Exception as e:
            logger.error(f"生成响应失败: {str(e)}")
            raise HTTPException(status_code=500, detail=f"生成响应失败: {str(e)}")

async def generate_response_async(prompt: str, history: List[List[str]], max_length: int,
                                 temperature: float, top_p: float) -> tuple:
    """异步生成响应"""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(
        executor, 
        generate_response_sync,
        prompt, history, max_length, temperature, top_p
    )

@app.post("/chat", response_model=ChatResponse, tags=["聊天"])
async def chat(request: ChatRequest):
    """
    聊天接口
    
    参数:
    - prompt: 用户输入文本
    - history: 可选的历史对话记录
    - max_length: 最大生成长度 (默认8192)
    - temperature: 温度参数，控制随机性 (默认0.7)
    - top_p: top-p采样参数 (默认0.8)
    - stream: 是否流式输出 (暂不支持)
    - session_id: 会话ID，用于保持对话历史
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="模型未加载，服务不可用")
    
    start_total = time.time()
    
    # 验证参数
    if not request.prompt or not request.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt不能为空")
    
    if request.max_length > 32768:
        raise HTTPException(status_code=400, detail="max_length不能超过32768")
    
    if request.temperature <= 0 or request.temperature > 2:
        raise HTTPException(status_code=400, detail="temperature应在0到2之间")
    
    if request.top_p <= 0 or request.top_p > 1:
        raise HTTPException(status_code=400, detail="top_p应在0到1之间")
    
    # 处理历史记录
    history = request.history or []
    
    # 如果有session_id，尝试从缓存获取历史
    if request.session_id:
        cached_history = get_cached_history(request.session_id)
        if cached_history:
            history = cached_history
    
    # 检查显存状态，如果不足则清理
    if device and device.type == "cuda":
        gpu_info = get_gpu_memory_pytorch()
        if gpu_info and gpu_info['free'] < 500:  # 剩余少于500MB
            logger.warning(f"显存不足，剩余{gpu_info['free']:.1f}MB，正在清理...")
            clear_memory()
    
    try:
        # 生成响应
        response, updated_history, time_cost, token_count = await generate_response_async(
            prompt=request.prompt,
            history=history,
            max_length=min(request.max_length, 8192),  # 确保不超过模型限制
            temperature=request.temperature,
            top_p=request.top_p
        )
        
        # 如果有session_id，保存历史到缓存
        if request.session_id:
            save_history_to_cache(request.session_id, updated_history)
        
        total_time = time.time() - start_total
        
        logger.info(f"请求处理完成: prompt长度={len(request.prompt)}, "
                   f"响应长度={len(response)}, 耗时={total_time:.2f}s")
        
        return ChatResponse(
            response=response,
            history=updated_history,
            time_cost=total_time,
            token_count=token_count,
            session_id=request.session_id
        )
        
    except Exception as e:
        logger.error(f"处理请求失败: {str(e)}")
        raise HTTPException(status_code=500, detail=f"处理请求失败: {str(e)}")

@app.delete("/clear_cache/{session_id}", tags=["缓存"])
async def clear_cache(session_id: str):
    """清理指定会话的缓存"""
    with cache_lock:
        if session_id in conversation_cache:
            del conversation_cache[session_id]
            return {"message": f"会话 {session_id} 的缓存已清理"}
        else:
            return {"message": f"会话 {session_id} 不存在或已清理"}

# ==================== 启动服务器 ====================
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="ChatGLM2 API服务")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="监听主机地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    parser.add_argument("--reload", action="store_true", help="是否启用热重载（开发模式）")
    parser.add_argument("--workers", type=int, default=1, help="工作进程数")
    
    args = parser.parse_args()
    
    logger.info(f"🚀 启动ChatGLM2 API服务: http://{args.host}:{args.port}")
    logger.info(f"📚 API文档: http://{args.host}:{args.port}/docs")
    logger.info(f"📖 ReDoc文档: http://{args.host}:{args.port}/redoc")
    
    # 注意：这里使用 "chatglm2_api:app" 因为文件名为 chatglm2_api.py
    uvicorn.run(
        "chatglm2_api:app",  # 模块名:应用实例
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers,
        log_level="info"
    )