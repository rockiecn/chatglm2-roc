import requests
import json

# 测试API服务
def test_api():
    url = "http://localhost:8000"
    
    print("1. 测试健康检查...")
    response = requests.get(f"{url}/health")
    print(f"   状态: {response.status_code}")
    print(f"   响应: {response.json()}")
    
    print("\n2. 测试模型信息...")
    response = requests.get(f"{url}/info")
    print(f"   状态: {response.status_code}")
    print(f"   响应: {response.json()}")
    
    print("\n3. 测试聊天接口...")
    data = {
        "prompt": "你好，请介绍一下你自己",
        "temperature": 0.7,
        "max_length": 1000
    }
    response = requests.post(f"{url}/chat", json=data)
    print(f"   状态: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"   响应: {result['response'][:100]}...")
        print(f"   耗时: {result['time_cost']:.2f}s")
    else:
        print(f"   错误: {response.text}")
    
    print("\n4. 测试带会话的聊天...")
    session_data = {
        "prompt": "中国的首都是哪里？",
        "session_id": "test_session_001",
        "temperature": 0.7
    }
    response = requests.post(f"{url}/chat", json=session_data)
    if response.status_code == 200:
        result = response.json()
        print(f"   第一次回答: {result['response'][:50]}...")
    
    # 第二次问题，应该能记住上下文
    follow_up = {
        "prompt": "那里有什么著名的景点？",
        "session_id": "test_session_001",
        "temperature": 0.7
    }
    response = requests.post(f"{url}/chat", json=follow_up)
    if response.status_code == 200:
        result = response.json()
        print(f"   第二次回答: {result['response'][:50]}...")

if __name__ == "__main__":
    try:
        test_api()
    except requests.exceptions.ConnectionError:
        print("❌ 无法连接到API服务，请确保服务器已启动")
        print("   运行命令: python server.py")
    except Exception as e:
        print(f"❌ 测试失败: {e}")