"""
Kokoro 语音合成独立服务
启动后监听本地端口 10097，接收文本合成请求，返回 WAV 文件路径列表
模型在服务启动时加载一次，后续请求复用
"""
import os
import sys

# ===== 必须在所有 import 之前设置环境变量 =====
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import json
import datetime
import numpy as np
import soundfile as sf
from http.server import HTTPServer, BaseHTTPRequestHandler
from logger import log

_base_dir = os.path.dirname(os.path.abspath(__file__))
_audio_dir = os.path.join(_base_dir, "xiaohua", "voicebot", "audio", "kokoro")
_model_dir = os.path.join(_base_dir, "xiaohua", "voicebot", "model", "kokoro")
os.makedirs(_audio_dir, exist_ok=True)

# ===== 重定向 hf_hub_download 到本地模型目录 =====
# Kokoro 内部使用 hf_hub_download 从 HuggingFace 下载模型和音色文件，
# 在国内网络环境下无法访问，这里将下载请求重定向到本地模型目录。
# 本地模型目录结构：
#   xiaohua/voicebot/model/kokoro/
#   ├── config.json
#   ├── kokoro-v1_0.pth
#   └── voices/
#       ├── af_heart.pt
#       ├── af_nicole.pt
#       └── ...
import huggingface_hub

_original_hf_hub_download = huggingface_hub.hf_hub_download


def _local_hf_hub_download(repo_id, filename, **kwargs):
    """重定向到本地模型文件，避免网络请求"""
    local_path = os.path.join(_model_dir, filename)
    if os.path.exists(local_path):
        return local_path
    raise FileNotFoundError(
        f"Kokoro 模型文件未找到: {local_path}\n"
        f"请将模型文件下载到 {_model_dir} 目录"
    )


huggingface_hub.hf_hub_download = _local_hf_hub_download

# ===== 恢复真实的 transformers 模块 =====
# tts_server.py 可能已用 MagicMock 替换了 transformers，而 Kokoro 依赖
# 真实的 transformers（AlbertConfig、AlbertModel），需要在此恢复。
import unittest.mock
if 'transformers' in sys.modules and isinstance(sys.modules['transformers'], unittest.mock.MagicMock):
    del sys.modules['transformers']

# 同时 patch kokoro 内部模块中已导入的引用
import kokoro.model
import kokoro.pipeline

kokoro.model.hf_hub_download = _local_hf_hub_download
kokoro.pipeline.hf_hub_download = _local_hf_hub_download

# 全局模型引用
_pipeline = None

# 可用音色（仅列出已下载的音色文件）
VOICES = {
    "温柔甜美": "af_heart",
    "知性优雅": "af_nicole",
    "沉稳大气": "af_sarah",
    "清新自然": "af_sky",
    "男声沉稳": "am_adam",
    "男声磁性": "am_michael",
}


def _load_model():
    """加载 Kokoro 模型（仅加载一次）"""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    # 检查模型文件是否存在
    if not os.path.exists(os.path.join(_model_dir, "config.json")):
        raise FileNotFoundError(
            f"Kokoro 模型 config.json 未找到: {_model_dir}\n"
            f"请从 https://hf-mirror.com/hexgrad/Kokoro-82M 下载模型文件"
        )

    from kokoro import KPipeline

    log("[Kokoro Server] 正在加载 Kokoro 模型...")
    _pipeline = KPipeline(lang_code='z')  # 'z' = 中文
    log("[Kokoro Server] 模型加载完成")
    return _pipeline


def synthesize_text(text: str, voice_name: str = "温柔甜美") -> list:
    """合成文本，返回生成的 WAV 文件路径列表"""
    pipeline = _load_model()
    voice_key = VOICES.get(voice_name, "af_heart")

    sentences = _split_sentences(text)
    if not sentences:
        return []

    files = []
    for sentence in sentences:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        wav_path = os.path.join(_audio_dir, f"{timestamp}.wav")

        try:
            generator = pipeline(sentence, voice=voice_key, speed=1.0)
            for i, (gs, ps, audio) in enumerate(generator):
                sf.write(wav_path, audio, 24000)
                files.append(wav_path)
                log(f"[Kokoro Server] 合成完成: {sentence[:20]}... → {os.path.basename(wav_path)}")
                break  # 单句只取第一个生成结果
        except Exception as e:
            log(f"[Kokoro Server] 合成失败 '{sentence[:20]}...': {e}")

    return files


def _split_sentences(text: str) -> list:
    """将文本按中文标点分句"""
    import re
    parts = re.split(r'([。！？；\n])', text)
    sentences = []
    buf = ""
    for part in parts:
        if part in '。！？；\n':
            buf += part
            if buf.strip():
                sentences.append(buf.strip())
            buf = ""
        else:
            buf += part
    if buf.strip():
        sentences.append(buf.strip())
    return sentences


class KokoroRequestHandler(BaseHTTPRequestHandler):
    """Kokoro 服务 HTTP 请求处理器"""

    def log_message(self, format, *args):
        """重定向日志到 log()"""
        log(f"[Kokoro Server HTTP] {args[0]}")

    def _send_json(self, data: dict, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        if self.path == "/health":
            self._send_json({"status": "ok", "model_loaded": _pipeline is not None})
        elif self.path == "/voices":
            self._send_json({"voices": list(VOICES.keys())})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path == "/synthesize":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body.decode("utf-8"))

                text = data.get("text", "").strip()
                voice = data.get("voice", "温柔甜美")

                if not text:
                    self._send_json({"error": "text 不能为空"}, 400)
                    return

                log(f"[Kokoro Server] 收到合成请求: voice={voice}, text={text[:50]}...")
                files = synthesize_text(text, voice)

                self._send_json({
                    "status": "ok",
                    "files": files,
                    "count": len(files),
                })

            except json.JSONDecodeError:
                self._send_json({"error": "JSON 解析失败"}, 400)
            except Exception as e:
                log(f"[Kokoro Server] 合成出错: {e}")
                self._send_json({"error": str(e)}, 500)
        else:
            self._send_json({"error": "not found"}, 404)


class KokoroServer:
    """Kokoro 服务管理器"""

    def __init__(self, host: str = "127.0.0.1", port: int = 10097):
        self.host = host
        self.port = port
        self._server: HTTPServer = None
        self._stop_flag = False

    def run(self):
        """启动服务（阻塞，在单独线程中调用）"""
        log(f"[Kokoro Server] 启动于 http://{self.host}:{self.port}")
        _load_model()  # 启动时加载模型

        self._server = HTTPServer((self.host, self.port), KokoroRequestHandler)
        self._stop_flag = False

        try:
            while not self._stop_flag:
                self._server.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            self._server.server_close()
            log("[Kokoro Server] 服务已关闭")

    def stop(self):
        """停止服务"""
        self._stop_flag = True
        try:
            import urllib.request
            urllib.request.urlopen(f"http://{self.host}:{self.port}/health", timeout=1)
        except Exception:
            pass


if __name__ == "__main__":
    server = KokoroServer()
    server.run()