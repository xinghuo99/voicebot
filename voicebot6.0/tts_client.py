"""
MeloTTS 服务客户端
通过 HTTP API 调用 TTS 服务，合成语音并返回文件路径列表
"""
import json
import urllib.request
import urllib.error
from logger import log


TTS_SERVER_URL = "http://127.0.0.1:10096"


def check_health(timeout: float = 2.0) -> bool:
    """检查 TTS 服务是否可用"""
    try:
        req = urllib.request.Request(f"{TTS_SERVER_URL}/health")
        resp = urllib.request.urlopen(req, timeout=timeout)
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("status") == "ok"
    except Exception:
        return False


def synthesize(text: str, voice: str = "female", timeout: float = 300.0) -> list:
    """
    调用 TTS 服务合成语音
    
    Args:
        text: 要合成的文本
        voice: 语音风格 ("female" 或 "male")
        timeout: 请求超时时间（秒），合成可能需要较长时间
    
    Returns:
        WAV 文件路径列表
    """
    data = json.dumps({"text": text, "voice": voice}).encode("utf-8")
    req = urllib.request.Request(
        f"{TTS_SERVER_URL}/synthesize",
        data=data,
        headers={"Content-Type": "application/json"},
    )

    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        result = json.loads(resp.read().decode("utf-8"))
        if result.get("status") == "ok":
            files = result.get("files", [])
            log(f"[TTS Client] 合成完成，共 {len(files)} 个文件")
            return files
        else:
            log(f"[TTS Client] 合成失败: {result.get('error')}")
            return []
    except urllib.error.URLError as e:
        log(f"[TTS Client] 连接 TTS 服务失败: {e}")
        return []
    except Exception as e:
        log(f"[TTS Client] 请求出错: {e}")
        return []