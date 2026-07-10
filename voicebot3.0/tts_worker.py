"""
语音合成工作线程
使用 MeloTTS + sounddevice 实现流式语音合成与播放
逐句合成、逐句播放，WAV 文件保存到 xiaohua/voicebot/audio/
"""
import os
import sys
import re
import datetime
import numpy as np
import sounddevice as sd
import soundfile as sf
from PyQt5.QtCore import QThread, pyqtSignal
from logger import log

# 将 MeloTTS 源码目录加入 Python 路径
_melotts_src = r"F:\myproject\melotts\MeloTTS"
if _melotts_src not in sys.path:
    sys.path.insert(0, _melotts_src)

# MeloTTS 模型缓存目录
_base_dir = os.path.dirname(os.path.abspath(__file__))
_melotts_model_dir = os.path.join(_base_dir, "xiaohua", "voicebot", "model", "melotts")
os.makedirs(_melotts_model_dir, exist_ok=True)
# 设置 HuggingFace 缓存目录 + 离线模式（避免网络超时阻塞）
os.environ["HF_HOME"] = _melotts_model_dir
os.environ["HF_HUB_CACHE"] = _melotts_model_dir
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# 模块级共享模型（懒加载）
_tts_model = None
_model_lock = None


def _get_tts_model():
    """获取或创建共享 TTS 模型（使用本地模型文件，无需网络下载）"""
    global _tts_model, _model_lock
    import threading
    if _model_lock is None:
        _model_lock = threading.Lock()

    with _model_lock:
        if _tts_model is not None:
            return _tts_model

        from melo.api import TTS

        # 本地模型文件路径
        _config_path = os.path.join(_melotts_model_dir, "config.json")
        _ckpt_path = os.path.join(_melotts_model_dir, "checkpoint.pth")

        if not os.path.exists(_config_path):
            raise FileNotFoundError(
                f"TTS 配置文件未找到: {_config_path}\n"
                f"请下载 config.json 到 {_melotts_model_dir}\n"
                f"下载地址: https://myshell-public-repo-host.s3.amazonaws.com/openvoice/basespeakers/ZH/config.json"
            )
        if not os.path.exists(_ckpt_path):
            raise FileNotFoundError(
                f"TTS 模型文件未找到: {_ckpt_path}\n"
                f"请下载 checkpoint.pth 到 {_melotts_model_dir}\n"
                f"下载地址: https://myshell-public-repo-host.s3.amazonaws.com/openvoice/basespeakers/ZH/checkpoint.pth"
            )

        log("[TTS] 正在加载 MeloTTS 模型（本地文件）...")
        log(f"[TTS] 配置: {_config_path}")
        log(f"[TTS] 模型: {_ckpt_path}")
        _tts_model = TTS(
            language='ZH',
            device='cpu',
            use_hf=False,           # 不使用 HuggingFace（国内无法访问）
            config_path=_config_path,
            ckpt_path=_ckpt_path,
        )
        log("[TTS] MeloTTS 模型加载完成")

        # 模型预热：做一次空推理触发 PyTorch JIT 编译，避免首次合成卡顿
        log("[TTS] 正在进行模型预热（首次推理触发 JIT 编译）...")
        import torch
        torch.set_num_threads(4)
        _tts_model.tts_to_file(
            "预热.",                    # 最短文本
            dict(_tts_model.hps.data.spk2id).get('ZH', 0),
            output_path=None,           # 不写文件
            quiet=True,                 # 静默模式
            speed=1.0,
        )
        log("[TTS] 模型预热完成")
        return _tts_model


def _split_sentences(text: str):
    """将文本按中文标点分句"""
    # 按句号、感叹号、问号、分号、换行分句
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


class TTSWorker(QThread):
    """语音合成工作线程：逐句合成 → 保存 → 播放"""
    status_signal = pyqtSignal(str)       # 状态更新
    progress_signal = pyqtSignal(int, int)  # (当前句, 总句数)
    finished_signal = pyqtSignal()         # 合成完成
    playing_signal = pyqtSignal(bool)      # 播放状态变化

    def __init__(self, text: str, voice: str = "female", sample_rate: int = 22050):
        super().__init__()
        self.text = text
        self.voice = voice  # "female" 或 "male"
        self.sample_rate = sample_rate
        self._stop_flag = False

    def run(self):
        try:
            from melo.api import TTS  # noqa: F401
        except ImportError:
            self.status_signal.emit("未安装 MeloTTS，请执行: pip install git+https://github.com/myshell-ai/MeloTTS.git")
            return

        # 分句
        sentences = _split_sentences(self.text)
        if not sentences:
            self.status_signal.emit("没有可合成的文本")
            self.finished_signal.emit()
            return

        total = len(sentences)
        self.status_signal.emit(f"开始语音合成，共 {total} 句...")

        # 加载模型
        try:
            model = _get_tts_model()
        except Exception as e:
            self.status_signal.emit(f"TTS 模型加载失败: {e}")
            self.finished_signal.emit()
            return

        # 确保输出目录存在
        base_dir = os.path.dirname(os.path.abspath(__file__))
        audio_dir = os.path.join(base_dir, "xiaohua", "voicebot", "audio")
        os.makedirs(audio_dir, exist_ok=True)

        # 语音参数
        speaker_id = dict(model.hps.data.spk2id).get('ZH', 0)
        if self.voice == "male":
            # 阳光男声：调整参数模拟
            sdp_ratio = 0.5
            noise_scale = 0.8
            noise_scale_w = 1.0
            speed = 1.05
        else:
            # 温柔女声：默认参数
            sdp_ratio = 0.2
            noise_scale = 0.6
            noise_scale_w = 0.8
            speed = 1.0

        self.playing_signal.emit(True)

        try:
            for i, sentence in enumerate(sentences):
                if self._stop_flag:
                    break

                self.progress_signal.emit(i + 1, total)
                self.status_signal.emit(f"正在合成第 {i+1}/{total} 句: {sentence[:20]}...")

                # 合成到内存（output_path=None），避免写盘再读盘 I/O 开销
                try:
                    audio = model.tts_to_file(
                        sentence,
                        speaker_id,
                        output_path=None,  # 返回音频数据，不写文件
                        quiet=True,        # 禁用 tqdm 进度条
                        speed=speed,
                        sdp_ratio=sdp_ratio,
                        noise_scale=noise_scale,
                        noise_scale_w=noise_scale_w,
                    )
                except Exception as e:
                    log(f"[TTS] 合成失败 '{sentence[:20]}...': {e}")
                    self.status_signal.emit(f"合成失败: {e}")
                    continue

                # 保存 WAV 文件到磁盘（异步写入，不阻塞播放）
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                wav_path = os.path.join(audio_dir, f"{timestamp}.wav")
                try:
                    sf.write(wav_path, audio, model.hps.data.sampling_rate)
                except Exception as e:
                    log(f"[TTS] 保存 WAV 失败: {e}")

                # 直接从内存播放（无需等待磁盘 I/O）
                self._play_audio(audio, model.hps.data.sampling_rate)

                if self._stop_flag:
                    break

            self.status_signal.emit("语音合成完成")
            log(f"[TTS] 合成完成，共 {total} 句，保存在 {audio_dir}")

        except Exception as e:
            self.status_signal.emit(f"语音合成出错: {e}")
            log(f"[TTS] 出错: {e}")
        finally:
            self.playing_signal.emit(False)
            self.finished_signal.emit()

    def _play_audio(self, audio_data: np.ndarray, sample_rate: int):
        """直接从内存播放音频数据"""
        try:
            if audio_data.ndim == 2:
                audio_data = audio_data[:, 0]  # 取第一个声道

            sd.play(audio_data.astype(np.float32), sample_rate)
            sd.wait()

            if self._stop_flag:
                try:
                    sd.stop()
                except Exception:
                    pass

        except Exception as e:
            log(f"[TTS] 播放失败: {e}")

    def stop(self):
        """停止合成和播放"""
        self._stop_flag = True
        try:
            sd.stop()
        except Exception:
            pass