"""
语音唤醒工作线程
使用 FunASR KWS 模型 (speech_charctc_kws_phone-xiaoyun) 持续监听
检测唤醒词 "小華小華"，检测到后发信号启动 FunASR 流式识别
模型存放于 xiaohua/voicebot/model/kws/
"""
import os
import time
import wave
import tempfile
import numpy as np
import sounddevice as sd
from PyQt5.QtCore import QThread, pyqtSignal
from logger import log

# 设置 KWS 模型缓存目录
_kws_base = os.path.dirname(os.path.abspath(__file__))
_kws_model_dir = os.path.join(_kws_base, "xiaohua", "voicebot", "model", "kws")
os.makedirs(_kws_model_dir, exist_ok=True)
os.environ["MODELSCOPE_CACHE"] = _kws_model_dir

# KWS 输出调试目录（修复 'FsmnKWS' object has no attribute 'writer'）
_kws_output_dir = os.path.join(_kws_model_dir, "outputs")
os.makedirs(_kws_output_dir, exist_ok=True)

# 模块级共享 KWS 模型（轻量级，独立于 ASR 模型）
_kws_model = None
_kws_model_lock = None


def _get_kws_model():
    """获取或创建共享 KWS 模型（线程安全）"""
    global _kws_model, _kws_model_lock
    import threading
    if _kws_model_lock is None:
        _kws_model_lock = threading.Lock()

    with _kws_model_lock:
        if _kws_model is not None:
            return _kws_model

        from funasr import AutoModel

        log(f"[KWS] 加载 KWS 模型，缓存目录: {_kws_model_dir}")
        _kws_model = AutoModel(
            model="iic/speech_charctc_kws_phone-xiaoyun",
            model_dir=_kws_model_dir,
            keywords="小華小華",
            output_dir=_kws_output_dir,
            device="cpu",
        )
        log("[KWS] KWS 模型加载完成")
        return _kws_model


class WakeWordWorker(QThread):
    """语音唤醒线程：使用 KWS 轻量模型后台持续监听唤醒词"""
    wake_signal = pyqtSignal()        # 唤醒词检测到
    status_signal = pyqtSignal(str)   # 状态更新

    def __init__(self, sample_rate: int = 16000):
        super().__init__()
        self.sample_rate = sample_rate
        self._stop_flag = False
        self._stream = None

        # 滑动窗口：保持约 2 秒的音频用于检测
        self._window_samples = int(sample_rate * 2.0)
        self._audio_buffer = []
        self._buffer_samples = 0

        # 检测间隔（每 500ms 检测一次，轻量级）
        self._detect_interval_ms = 500

        # 检测到唤醒词后的冷却时间（避免重复触发）
        self._cooldown_ms = 3000
        self._last_wake_time = 0

    def run(self):
        try:
            from funasr import AutoModel  # noqa: F401
        except ImportError:
            log("[KWS] funasr 未安装，唤醒功能不可用")
            return

        # 检查音频设备
        try:
            sd.check_input_settings(
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32'
            )
        except Exception as e:
            log(f"[KWS] 音频设备不可用: {e}")
            self.status_signal.emit("唤醒功能不可用（音频设备异常）")
            return

        self._stop_flag = False
        self._audio_buffer = []
        self._buffer_samples = 0
        self._last_wake_time = 0

        # 加载 KWS 模型（轻量级，独立于 ASR 模型）
        self.status_signal.emit("正在加载唤醒模型...")
        try:
            model = _get_kws_model()
        except Exception as e:
            log(f"[KWS] KWS 模型加载失败: {e}")
            self.status_signal.emit("唤醒功能不可用（模型加载失败）")
            return

        log("[KWS] 唤醒词监听已启动（KWS 轻量模型）")
        self.status_signal.emit("唤醒监听中...")

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32',
                callback=self._audio_callback,
                blocksize=int(self.sample_rate * 0.1),  # 100ms 块
            )
            self._stream.start()

            while not self._stop_flag:
                sd.sleep(self._detect_interval_ms)
                self._check_wake_word(model)

        except Exception as e:
            log(f"[KWS] 音频流错误: {e}")
        finally:
            self._cleanup()

    def _audio_callback(self, indata: np.ndarray, frames, time, status):
        """音频回调：累积到滑动窗口"""
        if self._stop_flag:
            return

        if status:
            log(f"[KWS] 音频回调状态: {status}")

        flat = indata[:, 0].copy() if indata.ndim == 2 else indata.copy().flatten()
        self._audio_buffer.append(flat)
        self._buffer_samples += len(flat)

        # 保持滑动窗口大小，丢弃旧数据
        while self._buffer_samples > self._window_samples and len(self._audio_buffer) > 0:
            removed = self._audio_buffer.pop(0)
            self._buffer_samples -= len(removed)

    def _check_wake_word(self, model):
        """检查滑动窗口中的音频是否包含唤醒词"""
        if self._buffer_samples < int(self.sample_rate * 1.0):
            return  # 至少需要 1 秒音频

        # 冷却时间检查
        now_ms = int(time.time() * 1000)
        if now_ms - self._last_wake_time < self._cooldown_ms:
            return

        try:
            # 拼接滑动窗口音频
            audio_data = np.concatenate(self._audio_buffer, axis=0).flatten()

            # 写入临时 WAV 文件供 KWS 模型推理
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
                with wave.open(tmp_path, 'wb') as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)  # 16-bit
                    wf.setframerate(self.sample_rate)
                    audio_int16 = np.clip(audio_data * 32767, -32768, 32767).astype(np.int16)
                    wf.writeframes(audio_int16.tobytes())

            # KWS 推理（KWS 模型不支持 cache 参数，直接传入音频文件路径）
            result = model.generate(input=tmp_path)

            # 清理临时文件
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

            # 检查结果
            if result and len(result) > 0:
                for item in result:
                    text = item.get("text", "") if isinstance(item, dict) else str(item)
                    if "小華" in text or "小华" in text:
                        log(f"[KWS] 检测到唤醒词: {text}")
                        self.wake_signal.emit()
                        self._last_wake_time = now_ms
                        # 清空缓冲区，准备下一次检测
                        self._audio_buffer = []
                        self._buffer_samples = 0
                        return

        except Exception as e:
            log(f"[KWS] 检测出错: {e}")

    def _cleanup(self):
        """清理资源"""
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._audio_buffer = []
        self._buffer_samples = 0

    def stop(self):
        """停止监听"""
        self._stop_flag = True