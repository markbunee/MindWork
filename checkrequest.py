import requests
import time

def check_api(url):
    try:
        start_time = time.time()
        response = requests.get(url, timeout=10) # 设置超时
        response_time = time.time() - start_time

        # 检查状态码和响应内容
        assert response.status_code == 200, f"状态码异常: {response.status_code}"
        assert response.json().get('expected_key') == 'expected_value', "响应内容不符预期"
        assert response_time < 1, f"响应过慢: {response_time}秒"

        print("✅ API检查通过！")
        return True

    except Exception as e:
        print(f"❌ API检查失败: {e}")
        # 可集成邮件、钉钉、企业微信等告警[1,5](@ref)
        return False

# 调用函数
check_api("https://api.example.com/endpoint")