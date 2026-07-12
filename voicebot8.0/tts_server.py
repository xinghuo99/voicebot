"""
MeloTTS 语音合成独立服务
启动后监听本地端口，接收文本合成请求，返回 WAV 文件路径列表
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

# ===== Mock transformers 模块，防止 AutoTokenizer 下载模型 =====
# melo/text/chinese_mix.py 和 melo/text/japanese.py 在模块级别调用
# AutoTokenizer.from_pretrained()，由于 TRANSFORMERS_OFFLINE=1 会返回 None，
# 导致后续 tokenizer.tokenize() 报 'NoneType' object has no attribute 'tokenize'。
# 这里用简单的空格分词器替代，因为 tokenizer 仅用于英文单词分词后传给 g2p_en。
import unittest.mock
class _SimpleTokenizer:
    """简单的空格分词器，替代 HuggingFace AutoTokenizer"""
    def tokenize(self, text):
        return text.strip().split()

class _MockAutoTokenizer:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return _SimpleTokenizer()

_mock_tf = unittest.mock.MagicMock()
_mock_tf.AutoTokenizer = _MockAutoTokenizer
sys.modules['transformers'] = _mock_tf

import json
import datetime
import threading
import numpy as np
import soundfile as sf
from http.server import HTTPServer, BaseHTTPRequestHandler
from logger import log

# 将 MeloTTS 源码目录加入 Python 路径
_melotts_src = r"F:\myproject\melotts\MeloTTS"
if _melotts_src not in sys.path:
    sys.path.insert(0, _melotts_src)

_base_dir = os.path.dirname(os.path.abspath(__file__))
_audio_dir = os.path.join(_base_dir, "xiaohua", "voicebot", "audio")
_melotts_model_dir = os.path.join(_base_dir, "xiaohua", "voicebot", "model", "melotts")
os.makedirs(_audio_dir, exist_ok=True)

# ===== 设置 NLTK 数据目录，避免 g2p_en 模块初始化时下载 cmudict =====
# melo/text/english.py 第 18 行 _g2p = G2p() 会触发 nltk 查找 cmudict，
# 如果 nltk_data 目录不存在，nltk 会尝试联网下载，在国内网络环境会失败。
# 这里将 nltk_data 路径指向项目本地目录，彻底避免网络请求。
_nltk_data_dir = os.path.join(_base_dir, "xiaohua", "voicebot", "nltk_data")
if os.path.isdir(_nltk_data_dir):
    os.environ["NLTK_DATA"] = _nltk_data_dir

# ===== 阻止 download_utils.py 模块级导入触发网络访问 =====
# melo/download_utils.py 在模块级别 import cached_path 和 huggingface_hub，
# 这两个包在被 import 时就会尝试访问网络（遥测、缓存验证等）。
# 由于我们使用 use_hf=False + 本地模型路径，这两个包永远不会被实际调用，
# 因此用 MagicMock 替换它们，彻底阻断网络请求。

#import unittest.mock
#sys.modules['cached_path'] = unittest.mock.MagicMock()
#sys.modules['huggingface_hub'] = unittest.mock.MagicMock()

# 全局模型引用
_tts_model = None


def _load_model():
    """加载 MeloTTS 模型（仅加载一次）"""
    global _tts_model
    if _tts_model is not None:
        return _tts_model

    from melo.api import TTS
    import torch
    torch.set_num_threads(4)

    _config_path = os.path.join(_melotts_model_dir, "config.json")
    _ckpt_path = os.path.join(_melotts_model_dir, "checkpoint.pth")

    if not os.path.exists(_config_path) or not os.path.exists(_ckpt_path):
        raise FileNotFoundError(f"模型文件未找到: {_melotts_model_dir}")

    log("[TTS Server] 正在加载 MeloTTS 模型...")
    _tts_model = TTS(
        language='ZH',
        device='cpu',
        use_hf=False,
        config_path=_config_path,
        ckpt_path=_ckpt_path,
    )

    # 模型预热
    log("[TTS Server] 正在进行模型预热...")
    speaker_id = dict(_tts_model.hps.data.spk2id).get('ZH', 0)
    _tts_model.tts_to_file("预热.", speaker_id, output_path=None, quiet=True, speed=1.0)
    log("[TTS Server] 模型加载 + 预热完成")
    return _tts_model


def synthesize_text(text: str, voice: str = "female") -> list:
    """合成文本，返回生成的 WAV 文件路径列表"""
    model = _load_model()
    speaker_id = dict(model.hps.data.spk2id).get('ZH', 0)

    # 语音参数
    if voice == "male":
        sdp_ratio, noise_scale, noise_scale_w, speed = 0.5, 0.8, 1.0, 1.05
    else:
        sdp_ratio, noise_scale, noise_scale_w, speed = 0.2, 0.6, 0.8, 1.0

    # 分句
    sentences = _split_sentences(text)
    if not sentences:
        return []

    files = []
    for sentence in sentences:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        wav_path = os.path.join(_audio_dir, f"{timestamp}.wav")

        try:
            audio = model.tts_to_file(
                sentence,
                speaker_id,
                output_path=None,
                quiet=True,
                speed=speed,
                sdp_ratio=sdp_ratio,
                noise_scale=noise_scale,
                noise_scale_w=noise_scale_w,
            )
            sf.write(wav_path, audio, model.hps.data.sampling_rate)
            files.append(wav_path)
            log(f"[TTS Server] 合成完成: {sentence[:20]}... → {os.path.basename(wav_path)}")
        except Exception as e:
            log(f"[TTS Server] 合成失败 '{sentence[:20]}...': {e}")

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


class TTSRequestHandler(BaseHTTPRequestHandler):
    """TTS 服务 HTTP 请求处理器"""

    def log_message(self, format, *args):
        """重定向日志到 log()"""
        log(f"[TTS Server HTTP] {args[0]}")

    def _send_json(self, data: dict, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        if self.path == "/health":
            self._send_json({"status": "ok", "model_loaded": _tts_model is not None})
        else:
            self._send_json({"error": "not found"}, 404)

    def do_POST(self):
        if self.path == "/synthesize":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body.decode("utf-8"))

                text = data.get("text", "").strip()
                voice = data.get("voice", "female")

                if not text:
                    self._send_json({"error": "text 不能为空"}, 400)
                    return

                log(f"[TTS Server] 收到合成请求: voice={voice}, text={text[:50]}...")
                files = synthesize_text(text, voice)

                self._send_json({
                    "status": "ok",
                    "files": files,
                    "count": len(files),
                })

            except json.JSONDecodeError:
                self._send_json({"error": "JSON 解析失败"}, 400)
            except Exception as e:
                log(f"[TTS Server] 合成出错: {e}")
                self._send_json({"error": str(e)}, 500)
        else:
            self._send_json({"error": "not found"}, 404)


class TTSServer:
    """TTS 服务管理器"""

    def __init__(self, host: str = "127.0.0.1", port: int = 10096):
        self.host = host
        self.port = port
        self._server: HTTPServer = None
        self._stop_flag = False

    def run(self):
        """启动服务（阻塞，在单独线程中调用）"""
        log(f"[TTS Server] 启动于 http://{self.host}:{self.port}")
        _load_model()  # 启动时加载模型

        self._server = HTTPServer((self.host, self.port), TTSRequestHandler)
        self._stop_flag = False

        try:
            while not self._stop_flag:
                self._server.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            self._server.server_close()
            log("[TTS Server] 服务已关闭")

    def stop(self):
        """停止服务"""
        self._stop_flag = True
        # 发送一个空请求来唤醒 handle_request
        try:
            import urllib.request
            urllib.request.urlopen(f"http://{self.host}:{self.port}/health", timeout=1)
        except Exception:
            pass


if __name__ == "__main__":
    server = TTSServer()
    server.run()