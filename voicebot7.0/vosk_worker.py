"""
Vosk 实时语音识别工作线程
使用 sounddevice 捕获音频，Vosk 进行流式识别
"""
import json
import queue
import numpy as np
import sounddevice as sd
from PyQt5.QtCore import QThread, pyqtSignal
from logger import log


class VoskWorker(QThread):
    text_signal = pyqtSignal(str)
    status_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, model_path: str, sample_rate: int = 16000):
        super().__init__()
        self.model_path = model_path
        self.sample_rate = sample_rate
        self._stop_flag = False
        self._stream = None
        self._rec = None
        self._model = None

    def run(self):
        try:
            import vosk
        except ImportError:
            self.error_signal.emit("未安装 vosk 库，请执行: pip install vosk")
            return

        try:
            self.status_signal.emit("正在加载 Vosk 模型...")
            self._model = vosk.Model(self.model_path)
            self._rec = vosk.KaldiRecognizer(self._model, self.sample_rate)
            self._rec.SetWords(True)
        except Exception as e:
            self.error_signal.emit(f"Vosk 模型加载失败: {str(e)}")
            return

        # 检查音频设备
        try:
            sd.check_input_settings(
                samplerate=self.sample_rate,
                channels=1,
                dtype='int16'
            )
        except Exception as e:
            self.error_signal.emit(f"音频设备不可用: {str(e)}")
            return

        self.status_signal.emit("Vosk 模型加载完成，开始监听...")

        self._stop_flag = False

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype='int16',
                callback=self._audio_callback
            )
            self._stream.start()

            while not self._stop_flag:
                sd.sleep(100)

        except Exception as e:
            self.error_signal.emit(f"音频流错误: {str(e)}")
        finally:
            self._cleanup()

    def _audio_callback(self, indata: np.ndarray, frames, time, status):
        """音频回调：将音频数据送入 Vosk 识别器"""
        if self._stop_flag:
            return

        if status:
            log(f"Vosk 音频回调状态: {status}")

        if not self._rec:
            return

        # 将 numpy 数组转换为 bytes
        audio_bytes = indata.tobytes()

        if self._rec.AcceptWaveform(audio_bytes):
            result = json.loads(self._rec.Result())
            text = result.get("text", "")
            if text:
                self.text_signal.emit(text)
            # 清除部分结果
            self.status_signal.emit("Vosk 识别中...")
        else:
            partial = json.loads(self._rec.PartialResult())
            partial_text = partial.get("partial", "")
            if partial_text:
                self.status_signal.emit(f"[识别中] {partial_text}")

    def _cleanup(self):
        """清理资源"""
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self._rec = None
        self._model = None

    def stop(self):
        """停止识别"""
        self._stop_flag = True