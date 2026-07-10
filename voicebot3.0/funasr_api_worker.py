"""
FunASR API 工作线程
连接本地 WebSocket API 服务，发送音频 chunk 并接收识别结果
"""
import json
import time
import numpy as np
import sounddevice as sd
from PyQt5.QtCore import QThread, pyqtSignal
from logger import log


class FunASRAPIWorker(QThread):
    text_signal = pyqtSignal(str)
    status_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, ws_url: str = "ws://127.0.0.1:10095", sample_rate: int = 16000):
        super().__init__()
        self.ws_url = ws_url
        self.sample_rate = sample_rate
        self._stop_flag = False
        self._stream = None
        self._ws = None

        # 流式参数（与服务端保持一致）
        self._chunk_stride = 10 * 960  # 9600 samples = 600ms

        # 音频缓冲区
        self._audio_buffer = []
        self._buffer_samples = 0
        self._last_text = ""  # 跟踪已发送文本，只发送增量

    def run(self):
        try:
            import websocket
        except ImportError:
            self.error_signal.emit("未安装 websocket-client 库，请执行: pip install websocket-client")
            return

        # 检查音频设备
        try:
            sd.check_input_settings(
                samplerate=self.sample_rate,
                channels=1,
                dtype='float32'
            )
        except Exception as e:
            self.error_signal.emit(f"音频设备不可用: {str(e)}")
            return

        self._stop_flag = False
        self._audio_buffer = []
        self._buffer_samples = 0

        # 连接 WebSocket 服务
        self.status_signal.emit("正在连接 FunASR API 服务...")
        try:
            self._ws = websocket.create_connection(self.ws_url, timeout=10)
        except Exception as e:
            self.error_signal.emit(f"无法连接 FunASR API 服务 ({self.ws_url}): {str(e)}")
            return

        self.status_signal.emit("FunASR API 服务已连接，开始监听...")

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
                sd.sleep(100)
                # 检查是否有足够数据形成一个 chunk
                self._check_and_send()

                # 接收服务端返回的结果
                self._receive_results()

        except Exception as e:
            self.error_signal.emit(f"音频流错误: {str(e)}")
        finally:
            self._cleanup()

    def _audio_callback(self, indata: np.ndarray, frames, time, status):
        """音频回调：累积音频数据"""
        if self._stop_flag:
            return

        if status:
            log(f"FunASR API 音频回调状态: {status}")

        # indata 是 2D (frames, channels)，统一转为 1D
        flat = indata[:, 0].copy() if indata.ndim == 2 else indata.copy().flatten()
        self._audio_buffer.append(flat)
        self._buffer_samples += len(flat)

    def _check_and_send(self):
        """检查是否累积了足够的数据，发送到服务端"""
        if self._buffer_samples < self._chunk_stride or self._ws is None:
            return

        # 拼接所有缓冲数据
        audio_data = np.concatenate(self._audio_buffer, axis=0).flatten()

        total = len(audio_data)
        pos = 0
        new_buffer = []
        new_buffer_samples = 0

        while pos + self._chunk_stride <= total:
            chunk = audio_data[pos:pos + self._chunk_stride]
            pos += self._chunk_stride

            try:
                # 发送 float32 字节数据
                self._ws.send_binary(chunk.tobytes())
            except Exception as e:
                self.status_signal.emit(f"[FunASR API] 发送失败: {str(e)}")
                return

        # 剩余数据保留
        if pos < total:
            remaining = audio_data[pos:]
            new_buffer.append(remaining)
            new_buffer_samples = len(remaining)

        self._audio_buffer = new_buffer if new_buffer else []
        self._buffer_samples = new_buffer_samples

    def _receive_results(self):
        """接收服务端返回的识别结果（非阻塞）"""
        if self._ws is None:
            return

        try:
            # 设置超时以非阻塞方式接收
            self._ws.settimeout(0.01)
            while True:
                try:
                    message = self._ws.recv()
                    if message:
                        try:
                            data = json.loads(message)
                            text = data.get("text", "")
                            if text and text != self._last_text:
                                if text.startswith(self._last_text):
                                    new_part = text[len(self._last_text):]
                                else:
                                    new_part = text
                                self._last_text = text
                                if new_part:
                                    self.text_signal.emit(new_part)
                                    self.status_signal.emit("FunASR API 识别中...")
                        except json.JSONDecodeError:
                            pass
                except Exception:
                    # 超时或无数据，退出循环
                    break
        except Exception:
            pass

    def _cleanup(self):
        """清理资源"""
        # 发送完成信号
        if self._ws:
            try:
                self._ws.send(json.dumps({"action": "finish"}))
                # 接收最终结果
                self._ws.settimeout(2.0)
                try:
                    message = self._ws.recv()
                    if message:
                        data = json.loads(message)
                        text = data.get("text", "")
                        if text and text != self._last_text:
                            if text.startswith(self._last_text):
                                new_part = text[len(self._last_text):]
                            else:
                                new_part = text
                            self._last_text = text
                            if new_part:
                                self.text_signal.emit(new_part)
                except Exception:
                    pass
            except Exception:
                pass

            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None

        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        self._audio_buffer = []

    def stop(self):
        """停止识别"""
        self._stop_flag = True