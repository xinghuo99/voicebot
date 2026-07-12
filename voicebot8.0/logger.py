"""
日志模块：同时 print 到控制台并写入日志文件
日志路径：xiaohua/voicebot/log/YYYYMMDD_HHMMSS.log
"""
import os
import sys
import datetime
import threading


_log_lock = threading.Lock()
_log_file = None
_log_initialized = False


def _init_log():
    """初始化日志文件"""
    global _log_file, _log_initialized
    if _log_initialized:
        return

    base_dir = os.path.dirname(os.path.abspath(__file__))
    log_dir = os.path.join(base_dir, "xiaohua", "voicebot", "log")
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"{timestamp}.log")
    _log_file = open(log_path, "a", encoding="utf-8")
    _log_initialized = True


def log(msg: str, level: str = "INFO"):
    """同时 print 和写入日志文件"""
    _init_log()

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] [{level}] {msg}"

    with _log_lock:
        print(line, flush=True)
        if _log_file:
            _log_file.write(line + "\n")
            _log_file.flush()


def close_log():
    """关闭日志文件"""
    global _log_file, _log_initialized
    with _log_lock:
        if _log_file:
            _log_file.close()
            _log_file = None
        _log_initialized = False