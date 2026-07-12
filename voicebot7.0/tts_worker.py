"""
语音合成播放工作线程
按顺序播放 TTS 服务生成的 WAV 文件列表
"""
import os
import numpy as np
import sounddevice as sd
import soundfile as sf
from PyQt5.QtCore import QThread, pyqtSignal
from logger import log


class TTSPlayer(QThread):
    """播放器工作线程：按顺序播放音频文件列表"""
    status_signal = pyqtSignal(str)         # 状态更新
    progress_signal = pyqtSignal(int, int)  # (当前第几个, 总数)
    finished_signal = pyqtSignal()          # 播放完成
    playing_signal = pyqtSignal(bool)       # 播放状态变化

    def __init__(self, files: list):
        super().__init__()
        self.files = files
        self._stop_flag = False

    def run(self):
        if not self.files:
            self.status_signal.emit("没有可播放的音频文件")
            self.finished_signal.emit()
            return

        total = len(self.files)
        self.status_signal.emit(f"开始播放，共 {total} 个音频文件...")
        self.playing_signal.emit(True)

        try:
            for i, filepath in enumerate(self.files):
                if self._stop_flag:
                    break

                if not os.path.exists(filepath):
                    log(f"[TTS Player] 文件不存在: {filepath}")
                    continue

                self.progress_signal.emit(i + 1, total)
                self.status_signal.emit(f"正在播放第 {i+1}/{total} 个: {os.path.basename(filepath)}")

                try:
                    audio_data, fs = sf.read(filepath, dtype='float32')
                    if audio_data.ndim == 2:
                        audio_data = audio_data[:, 0]

                    sd.play(audio_data.astype(np.float32), fs)
                    sd.wait()

                    if self._stop_flag:
                        try:
                            sd.stop()
                        except Exception:
                            pass
                        break

                except Exception as e:
                    log(f"[TTS Player] 播放失败 {filepath}: {e}")

            self.status_signal.emit("播放完成")
            log(f"[TTS Player] 播放完成，共 {total} 个文件")

        except Exception as e:
            self.status_signal.emit(f"播放出错: {e}")
            log(f"[TTS Player] 出错: {e}")
        finally:
            self.playing_signal.emit(False)
            self.finished_signal.emit()

    def stop(self):
        """停止播放"""
        self._stop_flag = True
        try:
            sd.stop()
        except Exception:
            pass