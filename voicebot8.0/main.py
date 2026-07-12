"""
语音实时识别程序 - 主窗口
支持 Vosk、FunASR 流式、FunASR API 三种方案
"""
import os
import sys

# 必须在导入 torch/funasr 之前设置，修复 Windows 上 c10.dll 初始化失败
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 限制 PyTorch CPU 线程数，避免线程竞争导致推理变慢
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

# 设置 modelscope 模型缓存目录，避免重复下载
_base_dir = os.path.dirname(os.path.abspath(__file__))
_model_cache = os.path.join(_base_dir, "xiaohua", "voicebot", "model", "funasr")
os.environ["MODELSCOPE_CACHE"] = _model_cache
os.makedirs(_model_cache, exist_ok=True)

_model_vosk = os.path.join(_base_dir, "xiaohua", "voicebot", "model", "vosk")
os.makedirs(_model_vosk, exist_ok=True)

import ctypes
import ctypes.wintypes
import threading
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QHBoxLayout, QPushButton, QTextEdit, QLabel, QMessageBox, QComboBox
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QIcon, QPixmap

# Windows 全局快捷键常量
MOD_ALT = 0x0001
MOD_WIN = 0x0008
WM_HOTKEY = 0x0312
HOTKEY_ID_FUNASR = 1   # ALT+X
HOTKEY_ID_TTS = 2       # Win+ALT+S

from vosk_worker import VoskWorker
from funasr_worker import FunASRWorker
from funasr_api_worker import FunASRAPIWorker
from funasr_server import FunASRServer
from wake_word_worker import WakeWordWorker
from tts_worker import TTSPlayer
from tts_server import TTSServer
import tts_client
from kokoro_server import KokoroServer
import kokoro_client
from logger import log, close_log


# 按钮样式模板
BTN_STYLE_BLUE = """
    QPushButton {{
        background-color: {bg};
        color: white;
        border: none;
        border-radius: 6px;
        padding: 10px 15px;
    }}
    QPushButton:hover {{ background-color: {hover}; }}
    QPushButton:pressed {{ background-color: {pressed}; }}
    QPushButton:disabled {{ background-color: #bdc3c7; color: #ecf0f1; }}
"""

BTN_STYLE_STOP = """
    QPushButton {{
        background-color: #e74c3c;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 10px 15px;
    }}
    QPushButton:hover {{ background-color: #c0392b; }}
    QPushButton:pressed {{ background-color: #a93226; }}
    QPushButton:disabled {{ background-color: #bdc3c7; color: #ecf0f1; }}
"""


class VoiceRecognitionWindow(QMainWindow):
    # 服务就绪信号（跨线程安全）
    _server_ready_signal = pyqtSignal()
    # 唤醒词检测信号
    _wake_signal = pyqtSignal()
    # TTS 合成完成信号
    _tts_synthesis_done = pyqtSignal(list)
    # Kokoro 合成完成信号
    _kokoro_synthesis_done = pyqtSignal(list)

    def __init__(self):
        super().__init__()
        self.vosk_worker: VoskWorker = None
        self.funasr_worker: FunASRWorker = None
        self.funasr_api_worker: FunASRAPIWorker = None
        self.wake_word_worker: WakeWordWorker = None
        self.tts_worker: TTSPlayer = None
        self._tts_files: list = []  # 最近合成的文件列表，用于重播

        # API 服务相关
        self._server_thread: threading.Thread = None
        self._server: FunASRServer = None
        self._server_ready = False

        # TTS 服务相关
        self._tts_server_thread: threading.Thread = None
        self._tts_server: TTSServer = None
        self._tts_server_ready = False
        self._tts_synthesis_thread: threading.Thread = None
        self._tts_cancelled = False
        self._tts_poll_timer: QTimer = None

        # Kokoro 服务相关
        self._kokoro_server_thread: threading.Thread = None
        self._kokoro_server: KokoroServer = None
        self._kokoro_server_ready = False
        self._kokoro_synthesis_thread: threading.Thread = None
        self._kokoro_cancelled = False
        self._kokoro_poll_timer: QTimer = None
        self._kokoro_files: list = []
        self.kokoro_worker: TTSPlayer = None

        # 服务就绪后自动开始识别
        self._server_ready_signal.connect(self._on_server_ready_dispatch)
        # 唤醒词检测后自动开始 FunASR 流式识别
        self._wake_signal.connect(self._on_wake_word_detected)
        # TTS 合成完成后启动播放
        self._tts_synthesis_done.connect(self._on_tts_synthesis_done)
        # Kokoro 合成完成后启动播放
        self._kokoro_synthesis_done.connect(self._on_kokoro_synthesis_done)

        # 记录哪个按钮触发了服务启动
        self._pending_recognition = None  # 'funasr' 或 'funasr_api'

        # 60秒无语音自动停止计时器
        self._silence_timer = QTimer(self)
        self._silence_timer.setInterval(60000)  # 60秒
        self._silence_timer.setSingleShot(True)
        self._silence_timer.timeout.connect(self._on_silence_timeout)

        # 话筒动画计时器
        self._mic_anim_timer = QTimer(self)
        self._mic_anim_timer.setInterval(500)  # 500ms 闪烁
        self._mic_anim_state = False

        # 播放动画计时器（laba1.png）
        self._play_anim_timer = QTimer(self)
        self._play_anim_timer.setInterval(300)  # 300ms
        self._play_anim_state = False
        self._laba_pixmap = None

        # 全局快捷键
        self._hotkey_registered = False

        self.init_ui()
        #self._init_wake_word()  # 语音唤醒 先注释掉
        self._register_hotkey()

    def init_ui(self):
        self.setWindowTitle("语音实时识别")
        self.setMinimumSize(750, 550)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setSpacing(10)
        layout.setContentsMargins(15, 15, 15, 15)

        # 标题
        title = QLabel("语音实时识别系统")
        title.setAlignment(Qt.AlignCenter)
        title.setFont(QFont("Microsoft YaHei", 16, QFont.Bold))
        title.setStyleSheet("color: #2c3e50; margin-bottom: 5px;")
        layout.addWidget(title)

        # 状态标签
        self.status_label = QLabel("就绪 - 请选择识别方案")
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setFont(QFont("Microsoft YaHei", 10))
        self.status_label.setStyleSheet("color: #7f8c8d; padding: 5px;")
        layout.addWidget(self.status_label)

        # 文本显示区域
        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.setFont(QFont("Microsoft YaHei", 12))
        self.text_edit.setPlaceholderText("识别结果将在此实时显示...")
        self.text_edit.setStyleSheet("""
            QTextEdit {
                border: 2px solid #bdc3c7;
                border-radius: 6px;
                padding: 10px;
                background-color: #ffffff;
            }
        """)
        layout.addWidget(self.text_edit, stretch=1)

        # 按钮区域
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(12)

        # 按钮1：Vosk
        self.btn_vosk = QPushButton("开始识别\n(Vosk)")
        self.btn_vosk.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        self.btn_vosk.setMinimumHeight(100)
        self.btn_vosk.setStyleSheet(BTN_STYLE_BLUE.format(
            bg="#3498db", hover="#2980b9", pressed="#2471a3"
        ))
        self.btn_vosk.clicked.connect(self.on_vosk_clicked)
        btn_layout.addWidget(self.btn_vosk)

        # 按钮2：FunASR 流式
        self.btn_funasr = QPushButton("开始识别\n(FunASR 流式)")
        self.btn_funasr.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        self.btn_funasr.setMinimumHeight(100)
        self.btn_funasr.setStyleSheet(BTN_STYLE_BLUE.format(
            bg="#27ae60", hover="#219a52", pressed="#1e8449"
        ))
        self.btn_funasr.clicked.connect(self.on_funasr_clicked)
        btn_layout.addWidget(self.btn_funasr)

        # 按钮3：FunASR API
        self.btn_funasr_api = QPushButton("开始识别\n(FunASR API)")
        self.btn_funasr_api.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        self.btn_funasr_api.setMinimumHeight(100)
        self.btn_funasr_api.setStyleSheet(BTN_STYLE_BLUE.format(
            bg="#8e44ad", hover="#7d3c98", pressed="#6c3483"
        ))
        self.btn_funasr_api.clicked.connect(self.on_funasr_api_clicked)
        btn_layout.addWidget(self.btn_funasr_api)

        # 按钮4：语音识别（voice.png 图标，动态话筒）
        self.btn_voice = QPushButton()
        self.btn_voice.setMinimumHeight(100)
        self.btn_voice.setMinimumWidth(70)
        self.btn_voice.setToolTip("语音识别 (FunASR 流式)")
        voice_png = os.path.join(_base_dir, "voice.png")
        if os.path.exists(voice_png):
            self._mic_icon_normal = QIcon(voice_png)
            self.btn_voice.setIcon(self._mic_icon_normal)
            self.btn_voice.setIconSize(self.btn_voice.sizeHint())
        else:
            self.btn_voice.setText("语音\n识别")
        self.btn_voice.setFont(QFont("Microsoft YaHei", 9, QFont.Bold))
        self.btn_voice.setStyleSheet(BTN_STYLE_BLUE.format(
            bg="#e67e22", hover="#d35400", pressed="#a04000"
        ))
        self.btn_voice.clicked.connect(self.on_voice_clicked)
        btn_layout.addWidget(self.btn_voice)

        layout.addLayout(btn_layout)

        # ========== 语音合成区域 ==========
        # 分隔标题
        tts_title = QLabel("语音合成系统")
        tts_title.setAlignment(Qt.AlignCenter)
        tts_title.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))
        tts_title.setStyleSheet("color: #2c3e50; margin-top: 10px;")
        layout.addWidget(tts_title)

        # 文本输入框
        self.tts_text_edit = QTextEdit()
        self.tts_text_edit.setFont(QFont("Microsoft YaHei", 12))
        self.tts_text_edit.setPlaceholderText("请输入或粘贴需要合成的文本...")
        self.tts_text_edit.setMaximumHeight(120)
        self.tts_text_edit.setStyleSheet("""
            QTextEdit {
                border: 2px solid #bdc3c7;
                border-radius: 6px;
                padding: 8px;
                background-color: #ffffff;
            }
        """)
        layout.addWidget(self.tts_text_edit)

        # 合成控制区域
        tts_ctrl_layout = QHBoxLayout()
        tts_ctrl_layout.setSpacing(12)

        # 语音风格下拉框
        self.voice_combo = QComboBox()
        self.voice_combo.addItems(["温柔女声", "阳光男声"])
        self.voice_combo.setCurrentIndex(0)  # 默认温柔女声
        self.voice_combo.setFont(QFont("Microsoft YaHei", 10))
        self.voice_combo.setMinimumHeight(42)
        self.voice_combo.setStyleSheet("""
            QComboBox {
                border: 2px solid #bdc3c7;
                border-radius: 6px;
                padding: 5px 10px;
                background-color: #ffffff;
                combobox-popup: 0; /* 确保下拉菜单可见 */
            }
            QComboBox QAbstractItemView {
                /* 设置下拉列表中文字的字体颜色 */
                selection-background-color: #3498db; /* 选中项的背景色 */
                selection-color: white; /* 选中项的文字颜色 */
                outline: 0; /* 移除轮廓 */
            }
            QComboBox:hover { border-color: #3498db; }
            QComboBox::drop-down { border: none; width: 24px; }
        """)
        tts_ctrl_layout.addWidget(self.voice_combo, stretch=1)

        # 合成按钮
        self.btn_tts = QPushButton("开始合成")
        self.btn_tts.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        self.btn_tts.setMinimumHeight(42)
        self.btn_tts.setStyleSheet(BTN_STYLE_BLUE.format(
            bg="#e67e22", hover="#d35400", pressed="#a04000"
        ))
        self.btn_tts.clicked.connect(self.on_tts_clicked)
        tts_ctrl_layout.addWidget(self.btn_tts, stretch=1)

        # 播放状态按钮 (laba1.png)
        self.btn_play_status = QPushButton()
        self.btn_play_status.setMinimumHeight(42)
        self.btn_play_status.setMinimumWidth(50)
        self.btn_play_status.setToolTip("播放状态")
        laba_png = os.path.join(_base_dir, "laba1.png")
        if os.path.exists(laba_png):
            self._laba_pixmap = QPixmap(laba_png)
            self.btn_play_status.setIcon(QIcon(self._laba_pixmap))
            self.btn_play_status.setIconSize(self.btn_play_status.sizeHint())
        else:
            self.btn_play_status.setText("播放")
        self.btn_play_status.setFont(QFont("Microsoft YaHei", 10))
        self.btn_play_status.setStyleSheet("""
            QPushButton {
                background-color: #ecf0f1;
                border: 2px solid #bdc3c7;
                border-radius: 6px;
            }
        """)
        self.btn_play_status.clicked.connect(self.on_play_status_clicked)
        tts_ctrl_layout.addWidget(self.btn_play_status)

        layout.addLayout(tts_ctrl_layout)

        # ========== Kokoro 语音合成区域 ==========
        kokoro_title = QLabel("Kokoro 语音合成")
        kokoro_title.setAlignment(Qt.AlignCenter)
        kokoro_title.setFont(QFont("Microsoft YaHei", 14, QFont.Bold))
        kokoro_title.setStyleSheet("color: #2c3e50; margin-top: 10px;")
        layout.addWidget(kokoro_title)

        # Kokoro 合成控制区域
        kokoro_ctrl_layout = QHBoxLayout()
        kokoro_ctrl_layout.setSpacing(12)

        # Kokoro 语音风格下拉框（8 种音色）
        self.kokoro_voice_combo = QComboBox()
        self.kokoro_voice_combo.addItems([
            "温柔甜美", "知性优雅", "沉稳大气",
            "清新自然", "男声沉稳", "男声磁性",
        ])
        self.kokoro_voice_combo.setCurrentIndex(0)  # 默认温柔甜美
        self.kokoro_voice_combo.setFont(QFont("Microsoft YaHei", 10))
        self.kokoro_voice_combo.setMinimumHeight(42)
        self.kokoro_voice_combo.setStyleSheet("""
            QComboBox {
                border: 2px solid #bdc3c7;
                border-radius: 6px;
                padding: 5px 10px;
                background-color: #ffffff;
            }
            QComboBox QAbstractItemView {
                selection-background-color: #3498db;
                selection-color: white;
                outline: 0;
            }
            QComboBox:hover { border-color: #3498db; }
            QComboBox::drop-down { border: none; width: 24px; }
        """)
        kokoro_ctrl_layout.addWidget(self.kokoro_voice_combo, stretch=1)

        # Kokoro 合成按钮
        self.btn_kokoro = QPushButton("开始合成\n(Kokoro)")
        self.btn_kokoro.setFont(QFont("Microsoft YaHei", 10, QFont.Bold))
        self.btn_kokoro.setMinimumHeight(42)
        self.btn_kokoro.setStyleSheet(BTN_STYLE_BLUE.format(
            bg="#16a085", hover="#138d75", pressed="#117a65"
        ))
        self.btn_kokoro.clicked.connect(self.on_kokoro_clicked)
        kokoro_ctrl_layout.addWidget(self.btn_kokoro, stretch=1)

        # Kokoro 播放状态按钮
        self.btn_kokoro_play = QPushButton()
        self.btn_kokoro_play.setMinimumHeight(42)
        self.btn_kokoro_play.setMinimumWidth(50)
        self.btn_kokoro_play.setToolTip("Kokoro 播放状态")
        if os.path.exists(laba_png):
            self.btn_kokoro_play.setIcon(QIcon(self._laba_pixmap))
            self.btn_kokoro_play.setIconSize(self.btn_kokoro_play.sizeHint())
        else:
            self.btn_kokoro_play.setText("播放")
        self.btn_kokoro_play.setFont(QFont("Microsoft YaHei", 10))
        self.btn_kokoro_play.setStyleSheet("""
            QPushButton {
                background-color: #ecf0f1;
                border: 2px solid #bdc3c7;
                border-radius: 6px;
            }
        """)
        self.btn_kokoro_play.clicked.connect(self.on_kokoro_play_status_clicked)
        kokoro_ctrl_layout.addWidget(self.btn_kokoro_play)

        layout.addLayout(kokoro_ctrl_layout)

        # 底部提示
        hint = QLabel(
            "提示：模型文件存放在 xiaohua/voicebot/model/ 下；"
            "ALT+X 快捷键启动/停止 FunASR 流式识别；"
            "Win+ALT+S 快捷键启动语音合成"
        )
        hint.setAlignment(Qt.AlignCenter)
        hint.setFont(QFont("Microsoft YaHei", 8))
        hint.setStyleSheet("color: #95a5a6;")
        layout.addWidget(hint)

    # ========== Vosk ==========

    def on_vosk_clicked(self):
        if self.vosk_worker and self.vosk_worker.isRunning():
            self.stop_vosk()
        else:
            self.start_vosk()

    def start_vosk(self):
        model_path = os.path.join(_base_dir, "xiaohua", "voicebot", "model", "vosk", "vosk-model-small-cn-0.22")
        if not os.path.exists(model_path):
            QMessageBox.warning(
                self, "模型未找到",
                f"Vosk 模型未找到，请下载中文模型到以下路径：\n\n{model_path}\n\n"
                "下载地址：https://alphacephei.com/vosk/models\n"
                "推荐下载：vosk-model-small-cn-0.22（约 42MB）"
            )
            return

        self.vosk_worker = VoskWorker(model_path)
        self.vosk_worker.text_signal.connect(self.append_text)
        self.vosk_worker.status_signal.connect(self.update_status)
        self.vosk_worker.error_signal.connect(self.on_worker_error)
        self.vosk_worker.finished.connect(self.on_vosk_finished)
        self.vosk_worker.start()

        self.btn_vosk.setText("停止识别\n(Vosk)")
        self.btn_vosk.setStyleSheet(BTN_STYLE_STOP)
        self._disable_other_buttons(self.btn_vosk)
        self.status_label.setText("Vosk 识别中...")
        log("Vosk 开始识别")

    def stop_vosk(self):
        if self.vosk_worker:
            self.vosk_worker.stop()
        self.update_status("正在停止 Vosk...")

    def on_vosk_finished(self):
        self.btn_vosk.setText("开始识别\n(Vosk)")
        self.btn_vosk.setStyleSheet(BTN_STYLE_BLUE.format(
            bg="#3498db", hover="#2980b9", pressed="#2471a3"
        ))
        self._enable_all_buttons()
        if self.status_label.text() == "正在停止 Vosk...":
            self.status_label.setText("就绪 - 请选择识别方案")

    # ========== FunASR 流式 ==========

    def on_funasr_clicked(self):
        if self.funasr_worker and self.funasr_worker.isRunning():
            self.stop_funasr()
        else:
            self.start_funasr()

    def start_funasr(self):
        # 先检查服务是否已启动
        if not self._server_ready:
            self.update_status("正在启动 FunASR 服务（首次运行需下载模型，请耐心等待）...")
            self.btn_funasr.setEnabled(False)
            self._pending_recognition = 'funasr'
            self._server = FunASRServer(on_ready=self._on_server_ready)
            self._server_thread = threading.Thread(
                target=self._server.run, daemon=True
            )
            self._server_thread.start()
            return
        # 服务已就绪，直接启动识别
        self._start_funasr_recognition()

    def _start_funasr_recognition(self):
        """启动 FunASR 流式识别（通过 WebSocket API）"""
        self.btn_funasr.setEnabled(True)
        self.funasr_worker = FunASRWorker()
        self.funasr_worker.text_signal.connect(self.append_text)
        self.funasr_worker.status_signal.connect(self.update_status)
        self.funasr_worker.error_signal.connect(self.on_worker_error)
        self.funasr_worker.finished.connect(self.on_funasr_finished)
        self.funasr_worker.start()

        self.btn_funasr.setText("停止识别\n(FunASR 流式)")
        self.btn_funasr.setStyleSheet(BTN_STYLE_STOP)
        self._disable_other_buttons(self.btn_funasr)
        self.status_label.setText("FunASR 流式识别中...")
        self._silence_timer.start()
        log("FunASR 流式开始识别（通过 API 服务）")

    def stop_funasr(self):
        if self.funasr_worker:
            self.funasr_worker.stop()
        self.update_status("正在停止 FunASR...")

    def on_funasr_finished(self):
        self.btn_funasr.setText("开始识别\n(FunASR 流式)")
        self.btn_funasr.setStyleSheet(BTN_STYLE_BLUE.format(
            bg="#27ae60", hover="#219a52", pressed="#1e8449"
        ))
        self._enable_all_buttons()
        self._silence_timer.stop()
        if self.status_label.text() == "正在停止 FunASR...":
            self.status_label.setText("就绪 - 请选择识别方案")

    # ========== FunASR API ==========

    def on_funasr_api_clicked(self):
        if self.funasr_api_worker and self.funasr_api_worker.isRunning():
            self.stop_funasr_api()
        else:
            self.start_funasr_api()

    def start_funasr_api(self):
        # 先检查服务是否已启动
        if not self._server_ready:
            self.update_status("正在启动 FunASR API 服务（首次运行需下载模型，请耐心等待）...")
            self.btn_funasr_api.setEnabled(False)
            self._pending_recognition = 'funasr_api'
            # 异步启动服务，不阻塞 UI
            self._server = FunASRServer(on_ready=self._on_server_ready)
            self._server_thread = threading.Thread(
                target=self._server.run, daemon=True
            )
            self._server_thread.start()
            return
        # 服务已就绪，直接启动识别
        self._start_funasr_api_recognition()

    def _on_server_ready(self):
        """服务启动完成后的回调（在服务线程中调用）"""
        self._server_ready = True
        log("FunASR API 服务已启动")
        self._server_ready_signal.emit()

    def _on_server_ready_dispatch(self):
        """根据触发来源启动对应的识别"""
        if self._pending_recognition == 'funasr':
            self._start_funasr_recognition()
        elif self._pending_recognition == 'funasr_api':
            self._start_funasr_api_recognition()
        self._pending_recognition = None

    def _start_funasr_api_recognition(self):
        """启动 API 方式识别"""
        self.btn_funasr_api.setEnabled(True)  # 恢复按钮（start_funasr_api 中可能被禁用）
        self.funasr_api_worker = FunASRAPIWorker()
        self.funasr_api_worker.text_signal.connect(self.append_text)
        self.funasr_api_worker.status_signal.connect(self.update_status)
        self.funasr_api_worker.error_signal.connect(self.on_worker_error)
        self.funasr_api_worker.finished.connect(self.on_funasr_api_finished)
        self.funasr_api_worker.start()

        self.btn_funasr_api.setText("停止识别\n(FunASR API)")
        self.btn_funasr_api.setStyleSheet(BTN_STYLE_STOP)
        self._disable_other_buttons(self.btn_funasr_api)
        self.status_label.setText("FunASR API 识别中...")
        self._silence_timer.start()

    def stop_funasr_api(self):
        if self.funasr_api_worker:
            self.funasr_api_worker.stop()
        self.update_status("正在停止 FunASR API...")

    def on_funasr_api_finished(self):
        self.btn_funasr_api.setText("开始识别\n(FunASR API)")
        self.btn_funasr_api.setStyleSheet(BTN_STYLE_BLUE.format(
            bg="#8e44ad", hover="#7d3c98", pressed="#6c3483"
        ))
        self._enable_all_buttons()
        self._silence_timer.stop()
        if self.status_label.text() == "正在停止 FunASR API...":
            self.status_label.setText("就绪 - 请选择识别方案")

    def _stop_server(self):
        """停止 FunASR API 服务"""
        if self._server:
            try:
                self._server.stop()
            except Exception:
                pass
            self._server = None
        if self._server_thread and self._server_thread.is_alive():
            self._server_thread.join(timeout=5)
            self._server_thread = None
        self._server_ready = False

    # ========== 通用方法 ==========

    def _disable_other_buttons(self, active_btn: QPushButton):
        """禁用除当前活动按钮外的其他按钮"""
        for btn in [self.btn_vosk, self.btn_funasr, self.btn_funasr_api, self.btn_voice, self.btn_tts, self.btn_kokoro]:
            if btn is not active_btn:
                btn.setEnabled(False)

    def _enable_all_buttons(self):
        """启用所有按钮"""
        self.btn_vosk.setEnabled(True)
        self.btn_funasr.setEnabled(True)
        self.btn_funasr_api.setEnabled(True)
        self.btn_voice.setEnabled(True)
        self.btn_tts.setEnabled(True)
        self.btn_kokoro.setEnabled(True)

    def append_text(self, text: str):
        """实时追加识别文本到 TextEdit"""
        self.text_edit.moveCursor(self.text_edit.textCursor().End)
        self.text_edit.insertPlainText(text)
        # 重置静默计时器（收到识别结果说明有语音）
        if self._silence_timer.isActive():
            self._silence_timer.stop()
        self._silence_timer.start()

    def update_status(self, text: str):
        self.status_label.setText(text)

    def on_worker_error(self, error_msg: str):
        QMessageBox.critical(self, "识别错误", error_msg)
        self.status_label.setText("错误 - 请检查后重试")
        self._enable_all_buttons()

    # ========== 按钮4：语音识别（voice.png）==========

    def on_voice_clicked(self):
        """语音按钮：使用 FunASR 流式识别，带话筒动画"""
        if self.funasr_worker and self.funasr_worker.isRunning():
            self.stop_funasr()
            self._stop_mic_animation()
        else:
            self.start_funasr()
            self._start_mic_animation()

    def _start_mic_animation(self):
        """启动话筒图标闪烁动画"""
        self._mic_anim_state = False
        self._mic_anim_timer.timeout.connect(self._toggle_mic_icon)
        self._mic_anim_timer.start()

    def _stop_mic_animation(self):
        """停止话筒动画，恢复默认图标"""
        self._mic_anim_timer.stop()
        try:
            self._mic_anim_timer.timeout.disconnect(self._toggle_mic_icon)
        except TypeError:
            pass
        if hasattr(self, '_mic_icon_normal'):
            self.btn_voice.setIcon(self._mic_icon_normal)

    def _toggle_mic_icon(self):
        """切换话筒图标状态（闪烁效果）"""
        self._mic_anim_state = not self._mic_anim_state
        if self._mic_anim_state:
            self.btn_voice.setIcon(QIcon())  # 空图标，表示"活跃"
        else:
            if hasattr(self, '_mic_icon_normal'):
                self.btn_voice.setIcon(self._mic_icon_normal)

    # ========== 全局快捷键 (RegisterHotKey) ==========

    def nativeEvent(self, eventType, message):
        """重写 nativeEvent 以捕获 WM_HOTKEY 消息"""
        if eventType == "windows_generic_MSG":
            msg = ctypes.wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                if msg.wParam == HOTKEY_ID_FUNASR:
                    self._on_hotkey()
                    return True, 0
                elif msg.wParam == HOTKEY_ID_TTS:
                    self._on_tts_hotkey()
                    return True, 0
        return super().nativeEvent(eventType, message)

    def _register_hotkey(self):
        """注册全局快捷键 ALT+X 和 Win+ALT+S（使用 Windows RegisterHotKey API）"""
        try:
            hwnd = int(self.winId())
            # ALT+X —— FunASR 流式识别
            if not ctypes.windll.user32.RegisterHotKey(hwnd, HOTKEY_ID_FUNASR, MOD_ALT, ord('X')):
                log("ALT+X 快捷键注册失败")
                return
            # Win+ALT+S —— 语音合成
            if not ctypes.windll.user32.RegisterHotKey(hwnd, HOTKEY_ID_TTS, MOD_WIN | MOD_ALT, ord('S')):
                log("Win+ALT+S 快捷键注册失败")
                return
            self._hotkey_registered = True
            log("全局快捷键已注册: ALT+X, Win+ALT+S")
        except Exception as e:
            log(f"全局快捷键注册失败: {e}")

    def _unregister_hotkey(self):
        """注销全局快捷键"""
        if self._hotkey_registered:
            try:
                hwnd = int(self.winId())
                ctypes.windll.user32.UnregisterHotKey(hwnd, HOTKEY_ID_FUNASR)
                ctypes.windll.user32.UnregisterHotKey(hwnd, HOTKEY_ID_TTS)
            except Exception:
                pass
            self._hotkey_registered = False

    def _on_hotkey(self):
        """ALT+X 快捷键回调：切换 FunASR 流式识别"""
        # 在 UI 线程中执行
        QTimer.singleShot(0, self._toggle_funasr)

    def _toggle_funasr(self):
        """切换 FunASR 流式识别状态"""
        if self.funasr_worker and self.funasr_worker.isRunning():
            self.stop_funasr()
        else:
            self.start_funasr()

    # ========== 语音唤醒 ==========

    def _init_wake_word(self):
        """初始化语音唤醒（使用 FunASR KWS 轻量模型）"""
        self.wake_word_worker = WakeWordWorker()
        self.wake_word_worker.wake_signal.connect(self._wake_signal.emit)
        self.wake_word_worker.status_signal.connect(self.update_status)
        self.wake_word_worker.start()

    def _on_wake_word_detected(self):
        """唤醒词检测到后，自动启动 FunASR 流式识别"""
        if self.funasr_worker and self.funasr_worker.isRunning():
            return  # 已经在识别中

        log("[WakeWord] 唤醒词触发，自动启动 FunASR 流式识别")
        self.start_funasr()

    def _on_silence_timeout(self):
        """60秒无语音，自动停止识别"""
        log("[Silence] 60秒无语音，自动停止识别")
        if self.funasr_worker and self.funasr_worker.isRunning():
            self.stop_funasr()
        if self.funasr_api_worker and self.funasr_api_worker.isRunning():
            self.stop_funasr_api()

    # ========== 语音合成 TTS ==========

    def on_tts_clicked(self):
        """合成按钮点击：开始合成"""
        if self.tts_worker and self.tts_worker.isRunning():
            self.stop_tts()
        elif self._tts_synthesis_thread and self._tts_synthesis_thread.is_alive():
            self._tts_cancelled = True
            self.update_status("正在取消合成...")
        else:
            self.start_tts()

    def start_tts(self):
        """开始语音合成"""
        text = self.tts_text_edit.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "提示", "请先输入需要合成的文本")
            return

        voice_idx = self.voice_combo.currentIndex()
        voice = "male" if voice_idx == 1 else "female"

        # 确保 TTS 服务已启动
        if not self._tts_server_ready:
            if tts_client.check_health(timeout=1.0):
                self._tts_server_ready = True
            else:
                self._start_tts_server()
                return

        self._do_start_tts(text, voice)

    def _do_start_tts(self, text: str, voice: str):
        """实际执行合成（TTS 服务已就绪）"""
        self._tts_cancelled = False
        self.btn_tts.setText("停止合成")
        self.btn_tts.setStyleSheet(BTN_STYLE_STOP)
        self.update_status("正在调用 TTS 服务合成语音...")
        log(f"TTS 开始合成，语音: {'阳光男声' if voice == 'male' else '温柔女声'}")

        self._tts_synthesis_thread = threading.Thread(
            target=self._do_synthesize, args=(text, voice), daemon=True
        )
        self._tts_synthesis_thread.start()

    def _do_synthesize(self, text: str, voice: str):
        """后台线程：调用 TTS 服务 API"""
        try:
            files = tts_client.synthesize(text, voice)
            if not self._tts_cancelled:
                self._tts_synthesis_done.emit(files if files else [])
        except Exception as e:
            log(f"[TTS] 合成异常: {e}")
            if not self._tts_cancelled:
                self._tts_synthesis_done.emit([])

    def _on_tts_synthesis_done(self, files: list):
        """合成完成回调（UI 线程），自动启动播放"""
        if self._tts_cancelled:
            self._reset_tts_ui()
            return

        if not files:
            self.update_status("合成失败，请检查 TTS 服务")
            self._reset_tts_ui()
            QMessageBox.warning(self, "错误", "TTS 服务合成失败，请检查服务状态")
            return

        self._tts_files = files
        self._start_playback(files)

    def _start_playback(self, files: list):
        """启动音频播放"""
        if not files:
            self.update_status("没有可播放的音频文件")
            return

        self.tts_worker = TTSPlayer(files)
        self.tts_worker.status_signal.connect(self.update_status)
        self.tts_worker.playing_signal.connect(self._on_tts_playing_changed)
        self.tts_worker.finished_signal.connect(self.on_tts_finished)
        self.tts_worker.start()

        self.btn_tts.setText("停止播放")
        self.update_status(f"开始播放，共 {len(files)} 个音频文件...")
        log(f"TTS 播放开始，共 {len(files)} 个文件")

    def on_play_status_clicked(self):
        """喇叭按钮点击：播放/停止最近合成的音频文件"""
        if self.tts_worker and self.tts_worker.isRunning():
            self.stop_tts()
        elif self._tts_files:
            self._start_playback(self._tts_files)
        else:
            self.update_status("没有可播放的音频文件，请先合成语音")

    def stop_tts(self):
        """停止语音合成/播放"""
        self._tts_cancelled = True
        if self.tts_worker:
            self.tts_worker.stop()
        self.update_status("正在停止...")

    def _reset_tts_ui(self):
        """重置 TTS UI 状态"""
        self.btn_tts.setText("开始合成")
        self.btn_tts.setStyleSheet(BTN_STYLE_BLUE.format(
            bg="#e67e22", hover="#d35400", pressed="#a04000"
        ))

    def on_tts_finished(self):
        """播放完成"""
        self._reset_tts_ui()
        if "正在停止" in self.status_label.text():
            self.update_status("就绪")

    def _start_tts_server(self):
        """启动 TTS 服务（异步，通过 QTimer 轮询等待就绪）"""
        self.update_status("正在启动 TTS 服务（首次需加载模型，请耐心等待）...")
        self.btn_tts.setEnabled(False)

        self._tts_server = TTSServer()
        self._tts_server_thread = threading.Thread(
            target=self._tts_server.run, daemon=True
        )
        self._tts_server_thread.start()

        # 用 QTimer 轮询等待服务就绪
        self._tts_poll_count = 0
        self._tts_poll_timer = QTimer(self)
        self._tts_poll_timer.setInterval(1000)
        self._tts_poll_timer.timeout.connect(self._poll_tts_server)
        self._tts_poll_timer.start()

    def _poll_tts_server(self):
        """轮询 TTS 服务健康状态"""
        self._tts_poll_count += 1
        if tts_client.check_health(timeout=1.0):
            self._tts_poll_timer.stop()
            self._tts_server_ready = True
            self.btn_tts.setEnabled(True)
            self.update_status("TTS 服务已就绪，开始合成...")
            log("[TTS] TTS 服务启动完成")
            # 重新触发合成
            QTimer.singleShot(0, self.on_tts_clicked)
        elif self._tts_poll_count >= 120:
            self._tts_poll_timer.stop()
            self.btn_tts.setEnabled(True)
            self._reset_tts_ui()
            self.update_status("TTS 服务启动失败")
            log("[TTS] TTS 服务启动超时")
            QMessageBox.warning(self, "错误", "TTS 服务启动失败，请检查模型文件")

    def _stop_tts_server(self):
        """停止 TTS 服务"""
        self._tts_server_ready = False
        if self._tts_poll_timer:
            self._tts_poll_timer.stop()
            self._tts_poll_timer = None
        if self._tts_server:
            try:
                self._tts_server.stop()
            except Exception:
                pass
            self._tts_server = None
        if self._tts_server_thread and self._tts_server_thread.is_alive():
            self._tts_server_thread.join(timeout=5)
            self._tts_server_thread = None

    def _on_tts_playing_changed(self, is_playing: bool):
        """播放状态变化：启动/停止扬声器动画"""
        if is_playing:
            self._start_play_animation()
        else:
            self._stop_play_animation()

    def _start_play_animation(self):
        """启动扬声器动画（闪烁效果）"""
        self._play_anim_state = False
        self._play_anim_timer.timeout.connect(self._toggle_play_icon)
        self._play_anim_timer.start()

    def _stop_play_animation(self):
        """停止扬声器动画，恢复默认图标"""
        self._play_anim_timer.stop()
        try:
            self._play_anim_timer.timeout.disconnect(self._toggle_play_icon)
        except TypeError:
            pass
        if self._laba_pixmap is not None:
            self.btn_play_status.setIcon(QIcon(self._laba_pixmap))

    def _toggle_play_icon(self):
        """切换扬声器图标状态（闪烁效果）"""
        self._play_anim_state = not self._play_anim_state
        if self._play_anim_state:
            self.btn_play_status.setIcon(QIcon())  # 空图标，表示"动态"
        else:
            if self._laba_pixmap is not None:
                self.btn_play_status.setIcon(QIcon(self._laba_pixmap))

    def _on_tts_hotkey(self):
        """Win+ALT 全局快捷键回调：触发语音合成"""
        QTimer.singleShot(0, self.on_tts_clicked)

    # ========== Kokoro 语音合成 ==========

    def on_kokoro_clicked(self):
        """Kokoro 合成按钮点击：开始合成"""
        if self.kokoro_worker and self.kokoro_worker.isRunning():
            self.stop_kokoro()
        elif self._kokoro_synthesis_thread and self._kokoro_synthesis_thread.is_alive():
            self._kokoro_cancelled = True
            self.update_status("正在取消 Kokoro 合成...")
        else:
            self.start_kokoro()

    def start_kokoro(self):
        """开始 Kokoro 语音合成"""
        text = self.tts_text_edit.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "提示", "请先输入需要合成的文本")
            return

        voice = self.kokoro_voice_combo.currentText()

        # 确保 Kokoro 服务已启动
        if not self._kokoro_server_ready:
            if kokoro_client.check_health(timeout=1.0):
                self._kokoro_server_ready = True
            else:
                self._start_kokoro_server()
                return

        self._do_start_kokoro(text, voice)

    def _do_start_kokoro(self, text: str, voice: str):
        """实际执行 Kokoro 合成（服务已就绪）"""
        self._kokoro_cancelled = False
        self.btn_kokoro.setText("停止合成")
        self.btn_kokoro.setStyleSheet(BTN_STYLE_STOP)
        self.update_status("正在调用 Kokoro 服务合成语音...")
        log(f"Kokoro 开始合成，语音: {voice}")

        self._kokoro_synthesis_thread = threading.Thread(
            target=self._do_kokoro_synthesize, args=(text, voice), daemon=True
        )
        self._kokoro_synthesis_thread.start()

    def _do_kokoro_synthesize(self, text: str, voice: str):
        """后台线程：调用 Kokoro 服务 API"""
        try:
            files = kokoro_client.synthesize(text, voice)
            if not self._kokoro_cancelled:
                self._kokoro_synthesis_done.emit(files if files else [])
        except Exception as e:
            log(f"[Kokoro] 合成异常: {e}")
            if not self._kokoro_cancelled:
                self._kokoro_synthesis_done.emit([])

    def _on_kokoro_synthesis_done(self, files: list):
        """Kokoro 合成完成回调（UI 线程），自动启动播放"""
        if self._kokoro_cancelled:
            self._reset_kokoro_ui()
            return

        if not files:
            self.update_status("Kokoro 合成失败，请检查服务")
            self._reset_kokoro_ui()
            QMessageBox.warning(self, "错误", "Kokoro 服务合成失败，请检查服务状态")
            return

        self._kokoro_files = files
        self._start_kokoro_playback(files)

    def _start_kokoro_playback(self, files: list):
        """启动 Kokoro 音频播放"""
        if not files:
            self.update_status("没有可播放的 Kokoro 音频文件")
            return

        self.kokoro_worker = TTSPlayer(files)
        self.kokoro_worker.status_signal.connect(self.update_status)
        self.kokoro_worker.playing_signal.connect(self._on_kokoro_playing_changed)
        self.kokoro_worker.finished_signal.connect(self.on_kokoro_finished)
        self.kokoro_worker.start()

        self.btn_kokoro.setText("停止播放")
        self.update_status(f"Kokoro 开始播放，共 {len(files)} 个音频文件...")
        log(f"Kokoro 播放开始，共 {len(files)} 个文件")

    def on_kokoro_play_status_clicked(self):
        """Kokoro 喇叭按钮点击：播放/停止最近合成的音频文件"""
        if self.kokoro_worker and self.kokoro_worker.isRunning():
            self.stop_kokoro()
        elif self._kokoro_files:
            self._start_kokoro_playback(self._kokoro_files)
        else:
            self.update_status("没有可播放的 Kokoro 音频文件，请先合成语音")

    def stop_kokoro(self):
        """停止 Kokoro 合成/播放"""
        self._kokoro_cancelled = True
        if self.kokoro_worker:
            self.kokoro_worker.stop()
        self.update_status("正在停止 Kokoro...")

    def _reset_kokoro_ui(self):
        """重置 Kokoro UI 状态"""
        self.btn_kokoro.setText("开始合成\n(Kokoro)")
        self.btn_kokoro.setStyleSheet(BTN_STYLE_BLUE.format(
            bg="#16a085", hover="#138d75", pressed="#117a65"
        ))

    def on_kokoro_finished(self):
        """Kokoro 播放完成"""
        self._reset_kokoro_ui()
        if "正在停止 Kokoro" in self.status_label.text():
            self.update_status("就绪")

    def _start_kokoro_server(self):
        """启动 Kokoro 服务（异步，通过 QTimer 轮询等待就绪）"""
        self.update_status("正在启动 Kokoro 服务（首次需加载模型，请耐心等待）...")
        self.btn_kokoro.setEnabled(False)

        self._kokoro_server = KokoroServer()
        self._kokoro_server_thread = threading.Thread(
            target=self._kokoro_server.run, daemon=True
        )
        self._kokoro_server_thread.start()

        # 用 QTimer 轮询等待服务就绪
        self._kokoro_poll_count = 0
        self._kokoro_poll_timer = QTimer(self)
        self._kokoro_poll_timer.setInterval(1000)
        self._kokoro_poll_timer.timeout.connect(self._poll_kokoro_server)
        self._kokoro_poll_timer.start()

    def _poll_kokoro_server(self):
        """轮询 Kokoro 服务健康状态"""
        self._kokoro_poll_count += 1
        if kokoro_client.check_health(timeout=1.0):
            self._kokoro_poll_timer.stop()
            self._kokoro_server_ready = True
            self.btn_kokoro.setEnabled(True)
            self.update_status("Kokoro 服务已就绪，开始合成...")
            log("[Kokoro] Kokoro 服务启动完成")
            QTimer.singleShot(0, self.on_kokoro_clicked)
        elif self._kokoro_poll_count >= 120:
            self._kokoro_poll_timer.stop()
            self.btn_kokoro.setEnabled(True)
            self._reset_kokoro_ui()
            self.update_status("Kokoro 服务启动失败")
            log("[Kokoro] Kokoro 服务启动超时")
            QMessageBox.warning(self, "错误", "Kokoro 服务启动失败，请检查模型文件")

    def _stop_kokoro_server(self):
        """停止 Kokoro 服务"""
        self._kokoro_server_ready = False
        if self._kokoro_poll_timer:
            self._kokoro_poll_timer.stop()
            self._kokoro_poll_timer = None
        if self._kokoro_server:
            try:
                self._kokoro_server.stop()
            except Exception:
                pass
            self._kokoro_server = None
        if self._kokoro_server_thread and self._kokoro_server_thread.is_alive():
            self._kokoro_server_thread.join(timeout=5)
            self._kokoro_server_thread = None

    def _on_kokoro_playing_changed(self, is_playing: bool):
        """Kokoro 播放状态变化：启动/停止扬声器动画"""
        if is_playing:
            self._kokoro_play_anim_state = False
            self._kokoro_play_anim_timer = QTimer(self)
            self._kokoro_play_anim_timer.setInterval(300)
            self._kokoro_play_anim_timer.timeout.connect(self._toggle_kokoro_play_icon)
            self._kokoro_play_anim_timer.start()
        else:
            if hasattr(self, '_kokoro_play_anim_timer') and self._kokoro_play_anim_timer:
                self._kokoro_play_anim_timer.stop()
                try:
                    self._kokoro_play_anim_timer.timeout.disconnect(self._toggle_kokoro_play_icon)
                except TypeError:
                    pass
            if self._laba_pixmap is not None:
                self.btn_kokoro_play.setIcon(QIcon(self._laba_pixmap))

    def _toggle_kokoro_play_icon(self):
        """切换 Kokoro 扬声器图标状态（闪烁效果）"""
        if not hasattr(self, '_kokoro_play_anim_state'):
            self._kokoro_play_anim_state = False
        self._kokoro_play_anim_state = not self._kokoro_play_anim_state
        if self._kokoro_play_anim_state:
            self.btn_kokoro_play.setIcon(QIcon())
        else:
            if self._laba_pixmap is not None:
                self.btn_kokoro_play.setIcon(QIcon(self._laba_pixmap))

    def closeEvent(self, event):
        """关闭窗口时停止所有线程"""
        # 停止静默计时器和动画
        self._silence_timer.stop()
        self._mic_anim_timer.stop()
        self._play_anim_timer.stop()
        self._unregister_hotkey()

        if self.tts_worker and self.tts_worker.isRunning():
            self.tts_worker.stop()
            self.tts_worker.wait(2000)

        if self.kokoro_worker and self.kokoro_worker.isRunning():
            self.kokoro_worker.stop()
            self.kokoro_worker.wait(2000)

        if self.wake_word_worker and self.wake_word_worker.isRunning():
            self.wake_word_worker.stop()
            self.wake_word_worker.wait(2000)

        if self.vosk_worker and self.vosk_worker.isRunning():
            self.vosk_worker.stop()
            self.vosk_worker.wait(2000)

        if self.funasr_worker and self.funasr_worker.isRunning():
            self.funasr_worker.stop()
            self.funasr_worker.wait(2000)

        if self.funasr_api_worker and self.funasr_api_worker.isRunning():
            self.funasr_api_worker.stop()
            self.funasr_api_worker.wait(2000)

        self._stop_server()
        self._stop_tts_server()
        self._stop_kokoro_server()
        close_log()
        event.accept()


def main():
    import asyncio
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei", 10))

    window = VoiceRecognitionWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()