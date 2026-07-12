"""
Kokoro 服务客户端
通过 HTTP API 调用 Kokoro 服务，合成语音并返回文件路径列表
"""
import json
import urllib.request
import urllib.error
from logger import log


KOKORO_SERVER_URL = "http://127.0.0.1:10097"


def check_health(timeout: float = 2.0) -> bool:
    """检查 Kokoro 服务是否可用"""
    try:
        req = urllib.request.Request(f"{KOKORO_SERVER_URL}/health")
        resp = urllib.request.urlopen(req, timeout=timeout)
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("status") == "ok"
    except Exception:
        return False


def synthesize(text: str, voice: str = "温柔甜美", timeout: float = 300.0) -> list:
    """
    调用 Kokoro 服务合成语音

    Args:
        text: 要合成的文本
        voice: 语音风格名称（如 "温柔甜美"、"男声磁性" 等）
        timeout: 请求超时时间（秒）

    Returns:
        WAV 文件路径列表
    """
    data = json.dumps({"text": text, "voice": voice}).encode("utf-8")
    req = urllib.request.Request(
        f"{KOKORO_SERVER_URL}/synthesize",
        data=data,
        headers={"Content-Type": "application/json"},
    )

    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        result = json.loads(resp.read().decode("utf-8"))
        if result.get("status") == "ok":
            files = result.get("files", [])
            log(f"[Kokoro Client] 合成完成，共 {len(files)} 个文件")
            return files
        else:
            log(f"[Kokoro Client] 合成失败: {result.get('error')}")
            return []
    except urllib.error.URLError as e:
        log(f"[Kokoro Client] 连接 Kokoro 服务失败: {e}")
        return []
    except Exception as e:
        log(f"[Kokoro Client] 请求出错: {e}")
        return []