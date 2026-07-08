"""
语音合成工作线程
使用 MeloTTS + sounddevice 实现流式语音合成与播放
逐句合成、逐句播放，WAV 文件保存到 xiaohua/voicebot/audio/
"""
import os
import re
import wave
import datetime
import numpy as np
import sounddevice as sd
from PyQt5.QtCore import QThread, pyqtSignal
from logger import log

# 模块级共享模型（懒加载）
_tts_model = None
_model_lock = None


def _get_tts_model():
    """获取或创建共享 TTS 模型"""
    global _tts_model, _model_lock
    import threading
    if _model_lock is None:
        _model_lock = threading.Lock()

    with _model_lock:
        if _tts_model is not None:
            return _tts_model

        from melo.api import TTS
        log("[TTS] 正在加载 MeloTTS 模型...")
        _tts_model = TTS(language='ZH', device='cpu')
        log("[TTS] MeloTTS 模型加载完成")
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
        speaker_id = model.hps.data.spk2id.get('ZH', 0)
        if self.voice == "male":
            # 阳光男声：调整参数模拟
            sdp_ratio = 0.3
            noise_scale = 0.5
            noise_scale_w = 0.9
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

                # 生成时间戳文件名
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                wav_path = os.path.join(audio_dir, f"{timestamp}.wav")

                # 合成到文件
                try:
                    model.tts_to_file(
                        sentence,
                        speaker_id,
                        wav_path,
                        speed=speed,
                        sdp_ratio=sdp_ratio,
                        noise_scale=noise_scale,
                        noise_scale_w=noise_scale_w,
                    )
                except Exception as e:
                    log(f"[TTS] 合成失败 '{sentence[:20]}...': {e}")
                    self.status_signal.emit(f"合成失败: {e}")
                    continue

                # 播放 WAV 文件
                self._play_wav(wav_path)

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

    def _play_wav(self, wav_path: str):
        """播放 WAV 文件"""
        try:
            with wave.open(wav_path, 'rb') as wf:
                channels = wf.getnchannels()
                fs = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
                audio_data = np.frombuffer(frames, dtype=np.int16)

                if channels == 2:
                    audio_data = audio_data.reshape(-1, 2)

                # 重采样到目标采样率（如果需要）
                if fs != self.sample_rate:
                    # 简单重采样
                    ratio = self.sample_rate / fs
                    new_len = int(len(audio_data) * ratio)
                    audio_data = np.interp(
                        np.linspace(0, len(audio_data) - 1, new_len),
                        np.arange(len(audio_data)),
                        audio_data.astype(np.float32)
                    ).astype(np.int16)

                sd.play(audio_data, self.sample_rate)
                sd.wait()

        except Exception as e:
            log(f"[TTS] 播放失败: {e}")

    def stop(self):
        """停止合成和播放"""
        self._stop_flag = True
        try:
            sd.stop()
        except Exception:
            pass