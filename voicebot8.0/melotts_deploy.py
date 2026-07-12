"""
MeloTTS 语音合成功能 — 一键部署脚本
=====================================

用途：在新电脑（Python 3.11.4）上部署 MeloTTS 语音合成功能，包括：
  1. 复制 MeloTTS 源码到目标目录
  2. 复制模型文件（config.json + checkpoint.pth）
  3. 安装所有 Python 依赖
  4. 创建 TTS 服务端、客户端、播放器文件
  5. 验证部署是否成功

使用方法：
  python melotts_deploy.py

前提条件：
  - 新电脑上已安装 Python 3.11.4（或 3.9~3.12）
  - 已将 MeloTTS 源码和模型文件拷贝到新电脑上（可通过 U 盘、网络共享等）
  - 运行脚本时会提示输入源码目录和模型目录

工作原理——from melo.api import TTS 如何跑起来：
  ┌─────────────────────────────────────────────────────────────┐
  │  melo/api.py 模块级导入链：                                   │
  │  ├── torch           (PyTorch CPU 版)                        │
  │  ├── librosa         (音频处理)                               │
  │  ├── soundfile       (音频文件读写)                            │
  │  ├── torchaudio      (音频处理)                               │
  │  ├── numpy           (数值计算)                               │
  │  ├── tqdm            (进度条，quiet=True 时不需要)              │
  │  ├── .utils ──────────────┬── scipy                          │
  │  │                        ├── melo.text.cleaner ──┬── chinese │
  │  │                        │                       │   ├── jieba
  │  │                        │                       │   ├── pypinyin
  │  │                        │                       │   └── cn2an
  │  │                        │                       ├── japanese
  │  │                        │                       ├── english
  │  │                        │                       │   └── g2p_en
  │  │                        │                       ├── chinese_mix
  │  │                        │                       ├── korean
  │  │                        │                       ├── french
  │  │                        │                       └── spanish
  │  │                        └── melo.text (symbols, tone_sandhi)
  │  ├── .commons         (纯 Python，无额外依赖)                  │
  │  ├── .models          (SynthesizerTrn，依赖 torch)            │
  │  ├── .split_utils     (分句，依赖 numpy, soundfile, torchaudio) │
  │  ├── .mel_processing  (频谱处理，依赖 torch)                   │
  │  └── .download_utils ─┬── cached_path (离线模式不需要)         │
  │                        └── huggingface_hub (离线模式不需要)    │
  │                                                              │
  │  ★ 关键：config.json 中设置 "disable_bert": true              │
  │    这样 BERT 模型 (hfl/chinese-roberta-wwm-ext-large)        │
  │    不会被加载，避免从 HuggingFace 下载模型                      │
  └─────────────────────────────────────────────────────────────┘
"""

import os
import sys
import shutil
import subprocess
import zipfile
import tempfile
import importlib
import datetime

# ============================================================
# 配置区 —— 可按需修改
# ============================================================

# 目标部署目录（脚本所在目录）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# MeloTTS 源码在目标机器上的存放路径
MELOTTS_TARGET_DIR = os.path.join(BASE_DIR, "melotts")

# 模型文件存放路径
MODEL_TARGET_DIR = os.path.join(BASE_DIR, "xiaohua", "voicebot", "model", "melotts")

# 音频输出目录
AUDIO_OUTPUT_DIR = os.path.join(BASE_DIR, "xiaohua", "voicebot", "audio")

# TTS 服务端口
TTS_SERVER_PORT = 10096

# Python 依赖列表
REQUIRED_PACKAGES = [
    # 核心
    "torch>=2.0",            # PyTorch（CPU 版即可，约 200MB）
    "numpy>=1.21,<2.5",      # 数值计算
    # 中文文本处理
    "jieba>=0.42",           # 中文分词
    "pypinyin>=0.49",        # 中文拼音转换
    "cn2an>=0.5",            # 中文数字转文字
    # 英文文本处理
    "g2p_en>=2.1",           # 英文音素转换
    # 音频处理
    "soundfile>=0.12",       # 音频文件读写
    "librosa>=0.10",         # 音频处理
    "torchaudio>=2.0",       # PyTorch 音频扩展
    "scipy>=1.7",            # 科学计算（utils.py 需要）
    # 离线模式必需（仅导入，不实际调用）
    "cached_path>=1.6",      # download_utils.py 模块级导入
    "huggingface_hub>=0.16", # download_utils.py 模块级导入
    "tqdm>=4.64",            # 进度条（api.py 模块级导入）
    # 通用
    "anyascii>=0.3",         # ASCII 转换
    # 播放器依赖（可选）
    "sounddevice>=0.4.6",    # 音频播放
]

# MeloTTS 源码中需要复制的文件/目录（相对于 melo 包根目录）
MELOTTS_REQUIRED_FILES = [
    # 核心模块
    "api.py",
    "models.py",
    "commons.py",
    "utils.py",
    "split_utils.py",
    "mel_processing.py",
    "download_utils.py",
    # 文本处理模块
    "text/__init__.py",
    "text/symbols.py",
    "text/cleaner.py",
    "text/cleaner_multiling.py",
    "text/tone_sandhi.py",
    "text/chinese.py",
    "text/chinese_bert.py",
    "text/chinese_mix.py",
    "text/english.py",
    "text/english_bert.py",
    "text/japanese.py",
    "text/japanese_bert.py",
    "text/korean.py",
    "text/ko_dictionary.py",
    "text/french.py",
    "text/french_bert.py",
    "text/spanish.py",
    "text/spanish_bert.py",
    # 数据文件
    "text/opencpop-strict.txt",
    "text/cmudict.rep",
    "text/cmudict_cache.pickle",
    # 子模块
    "text/english_utils/__init__.py",
    "text/english_utils/number_norm.py",
    "text/english_utils/time_norm.py",
    "text/english_utils/abbreviations.py",
    "text/fr_phonemizer/__init__.py",
    "text/fr_phonemizer/base.py",
    "text/fr_phonemizer/cleaner.py",
    "text/fr_phonemizer/fr_to_ipa.py",
    "text/fr_phonemizer/fr_symbols.json",
    "text/fr_phonemizer/french_symbols.txt",
    "text/fr_phonemizer/french_abbreviations.py",
    "text/fr_phonemizer/gruut_wrapper.py",
    "text/fr_phonemizer/punctuation.py",
    "text/fr_phonemizer/en_symbols.json",
    "text/fr_phonemizer/example_ipa.txt",
    "text/es_phonemizer/__init__.py",
    "text/es_phonemizer/base.py",
    "text/es_phonemizer/cleaner.py",
    "text/es_phonemizer/es_to_ipa.py",
    "text/es_phonemizer/es_symbols.json",
    "text/es_phonemizer/es_symbols_v2.json",
    "text/es_phonemizer/es_symbols.txt",
    "text/es_phonemizer/spanish_symbols.txt",
    "text/es_phonemizer/gruut_wrapper.py",
    "text/es_phonemizer/punctuation.py",
    "text/es_phonemizer/example_ipa.txt",
]


# ============================================================
# 工具函数
# ============================================================

def print_header(title: str):
    """打印分隔标题"""
    print()
    print("=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_step(step: int, total: int, desc: str):
    """打印步骤"""
    print(f"\n  [{step}/{total}] {desc}")


def print_ok(msg: str = ""):
    """打印成功"""
    print(f"  ✓ {msg}")


def print_err(msg: str):
    """打印错误"""
    print(f"  ✗ {msg}")


def print_info(msg: str):
    """打印信息"""
    print(f"    {msg}")


def ask_path(prompt: str, default: str = "") -> str:
    """询问用户输入路径"""
    if default:
        prompt = f"{prompt} [{default}]: "
    else:
        prompt = f"{prompt}: "
    result = input(prompt).strip().strip('"').strip("'")
    return result if result else default


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    """询问用户 Y/N"""
    suffix = " [Y/n]: " if default else " [y/N]: "
    answer = input(prompt + suffix).strip().lower()
    if not answer:
        return default
    return answer in ("y", "yes")


def check_python_version():
    """检查 Python 版本是否兼容"""
    major, minor = sys.version_info[:2]
    print_info(f"Python 版本: {major}.{minor}.{sys.version_info.micro}")
    if (major, minor) < (3, 9):
        print_err("Python 版本过低，需要 >= 3.9")
        return False
    if (major, minor) > (3, 12):
        print_info("Python 版本较新，兼容性未经充分测试，建议使用 3.9~3.12")
    return True


def check_pip():
    """检查 pip 是否可用"""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print_ok(f"pip 可用: {result.stdout.strip()}")
            return True
    except Exception:
        pass
    print_err("pip 不可用，请先安装 pip")
    return False


def install_package(package: str) -> bool:
    """安装单个 Python 包"""
    print_info(f"安装 {package} ...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", package,
             "-i", "https://pypi.tuna.tsinghua.edu.cn/simple",
             "--trusted-host", "pypi.tuna.tsinghua.edu.cn"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            return True
        else:
            # 如果国内镜像失败，尝试默认源
            print_info("  国内镜像失败，尝试默认源...")
            result2 = subprocess.run(
                [sys.executable, "-m", "pip", "install", package],
                capture_output=True, text=True
            )
            return result2.returncode == 0
    except Exception as e:
        print_err(f"安装失败: {e}")
        return False


def copy_file_with_dirs(src: str, dst: str):
    """复制文件，自动创建目标目录"""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


# ============================================================
# 部署步骤
# ============================================================

def step1_locate_source() -> tuple:
    """
    步骤 1：定位 MeloTTS 源码目录
    用户需要指定 MeloTTS 源码中 melo/ 包的父目录
    例如：F:/myproject/melotts/MeloTTS
    该目录下应包含 melo/api.py, melo/models.py 等
    """
    print_header("步骤 1：定位 MeloTTS 源码")

    print_info("MeloTTS 源码目录应包含 melo/ 子目录")
    print_info("melo/ 目录下应有 api.py, models.py, text/ 等文件")

    # 尝试自动检测
    auto_detected = ""
    candidates = [
        os.path.join(BASE_DIR, "melotts"),                    # 本地
        r"F:\myproject\melotts\MeloTTS",                      # 原始位置
        os.path.join(os.path.dirname(BASE_DIR), "melotts", "MeloTTS"),
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "melo", "api.py")):
            auto_detected = c
            print_info(f"自动检测到 MeloTTS 源码: {c}")
            break

    if not auto_detected:
        print_info("未自动检测到 MeloTTS 源码目录")
        print_info("请将 MeloTTS 源码拷贝到本机，并输入其路径")

    src_dir = ask_path("MeloTTS 源码目录路径", auto_detected)

    # 验证
    melo_api = os.path.join(src_dir, "melo", "api.py")
    melo_models = os.path.join(src_dir, "melo", "models.py")
    if not os.path.exists(melo_api):
        print_err(f"未找到 melo/api.py，请确认路径正确: {src_dir}")
        print_info("MeloTTS 源码可以从 GitHub 获取:")
        print_info("  git clone https://github.com/myshell-ai/MeloTTS.git")
        return None, None
    if not os.path.exists(melo_models):
        print_err(f"未找到 melo/models.py，源码不完整")
        return None, None

    print_ok(f"MeloTTS 源码目录: {src_dir}")
    return src_dir, os.path.join(src_dir, "melo")


def step2_locate_model() -> tuple:
    """
    步骤 2：定位模型文件
    需要两个文件：config.json 和 checkpoint.pth
    """
    print_header("步骤 2：定位模型文件")

    print_info("需要以下两个模型文件:")
    print_info("  1. config.json — 模型配置文件（含 disable_bert: true）")
    print_info("  2. checkpoint.pth — 模型权重文件（约 300MB）")

    # 尝试自动检测
    auto_detected = ""
    candidates = [
        os.path.join(BASE_DIR, "xiaohua", "voicebot", "model", "melotts"),
        r"F:\myproject\voicebot\xiaohua\voicebot\model\melotts",
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "config.json")) and \
           os.path.exists(os.path.join(c, "checkpoint.pth")):
            auto_detected = c
            print_info(f"自动检测到模型文件: {c}")
            break

    if not auto_detected:
        print_info("未自动检测到模型文件目录")
        print_info("模型文件可以从 HuggingFace 下载（需要网络）:")
        print_info("  https://huggingface.co/myshell-ai/MeloTTS-Chinese")
        print_info("下载 config.json 和 checkpoint.pth 放到同一目录下")

    model_dir = ask_path("模型文件目录路径", auto_detected)

    config_path = os.path.join(model_dir, "config.json")
    ckpt_path = os.path.join(model_dir, "checkpoint.pth")

    if not os.path.exists(config_path):
        print_err(f"未找到 config.json: {config_path}")
        return None, None
    if not os.path.exists(ckpt_path):
        print_err(f"未找到 checkpoint.pth: {ckpt_path}")
        return None, None

    # 验证 config.json 中有 disable_bert
    import json
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    if not config.get("data", {}).get("disable_bert", False):
        print_info("警告: config.json 中未设置 disable_bert: true")
        print_info("将自动添加此配置以避免加载 BERT 模型")
        config.setdefault("data", {})["disable_bert"] = True

    print_ok(f"模型文件目录: {model_dir}")
    print_info(f"  config.json: {os.path.getsize(config_path) / 1024:.1f} KB")
    print_info(f"  checkpoint.pth: {os.path.getsize(ckpt_path) / 1024 / 1024:.1f} MB")
    return model_dir, config if config.get("data", {}).get("disable_bert") else None


def step3_copy_source(src_dir: str) -> bool:
    """
    步骤 3：复制 MeloTTS 源码到目标目录
    """
    print_header("步骤 3：复制 MeloTTS 源码")

    if os.path.exists(MELOTTS_TARGET_DIR):
        if ask_yes_no(f"目标目录 {MELOTTS_TARGET_DIR} 已存在，是否覆盖？", True):
            shutil.rmtree(MELOTTS_TARGET_DIR)
        else:
            print_info("跳过复制源码")
            return True

    melo_src = os.path.join(src_dir, "melo")
    melo_dst = os.path.join(MELOTTS_TARGET_DIR, "melo")

    success_count = 0
    fail_count = 0

    for rel_path in MELOTTS_REQUIRED_FILES:
        src = os.path.join(src_dir, "melo", rel_path)
        dst = os.path.join(melo_dst, rel_path)
        if os.path.exists(src):
            copy_file_with_dirs(src, dst)
            success_count += 1
        else:
            print_info(f"跳过（不存在）: {rel_path}")
            fail_count += 1

    print_ok(f"复制完成: {success_count} 个文件成功, {fail_count} 个跳过")

    # 验证关键文件
    key_files = [
        os.path.join(melo_dst, "api.py"),
        os.path.join(melo_dst, "models.py"),
        os.path.join(melo_dst, "text", "chinese.py"),
    ]
    for f in key_files:
        if not os.path.exists(f):
            print_err(f"关键文件缺失: {f}")
            return False

    print_ok("关键文件验证通过")
    return True


def step4_copy_model(model_dir: str, config_override: dict = None) -> bool:
    """
    步骤 4：复制模型文件到目标目录
    """
    print_header("步骤 4：复制模型文件")

    os.makedirs(MODEL_TARGET_DIR, exist_ok=True)

    # 复制 config.json
    src_config = os.path.join(model_dir, "config.json")
    dst_config = os.path.join(MODEL_TARGET_DIR, "config.json")

    import json
    if config_override:
        # 使用修改后的配置（已添加 disable_bert）
        with open(dst_config, "w", encoding="utf-8") as f:
            json.dump(config_override, f, ensure_ascii=False, indent=2)
        print_ok("config.json 已写入（含 disable_bert: true）")
    else:
        shutil.copy2(src_config, dst_config)
        print_ok("config.json 已复制")

    # 复制 checkpoint.pth
    src_ckpt = os.path.join(model_dir, "checkpoint.pth")
    dst_ckpt = os.path.join(MODEL_TARGET_DIR, "checkpoint.pth")
    print_info("正在复制 checkpoint.pth（约 300MB，请耐心等待）...")
    shutil.copy2(src_ckpt, dst_ckpt)
    print_ok(f"checkpoint.pth 已复制 ({os.path.getsize(dst_ckpt) / 1024 / 1024:.1f} MB)")

    # 创建音频输出目录
    os.makedirs(AUDIO_OUTPUT_DIR, exist_ok=True)
    print_ok(f"音频输出目录已创建: {AUDIO_OUTPUT_DIR}")

    return True


def step4b_setup_nltk_data() -> bool:
    """
    步骤 4.5：设置 nltk_data 目录
    g2p_en.G2p() 初始化时需要 nltk 的 cmudict 和 averaged_perceptron_tagger_eng，
    如果 nltk_data 不存在，nltk 会尝试联网下载，在国内网络环境会失败。
    此步骤将 nltk_data 复制到项目本地目录，并设置 NLTK_DATA 环境变量。
    """
    print_header("步骤 4.5：设置 nltk_data")

    nltk_target = os.path.join(BASE_DIR, "xiaohua", "voicebot", "nltk_data")

    if os.path.exists(os.path.join(nltk_target, "corpora", "cmudict")):
        print_ok(f"nltk_data 已存在: {nltk_target}")
        return True

    print_info("nltk_data 是 g2p_en 库的必需数据文件（cmudict 发音字典 + 词性标注器）")
    print_info("如果当前计算机上已有 nltk_data，请提供其路径")
    print_info("nltk_data 通常位于: %APPDATA%\\nltk_data 或 ~/nltk_data")

    # 尝试自动检测
    auto_detected = ""
    candidates = [
        os.path.join(os.environ.get("APPDATA", ""), "nltk_data"),
        os.path.join(os.path.expanduser("~"), "nltk_data"),
        os.path.join(BASE_DIR, "xiaohua", "voicebot", "nltk_data"),
    ]
    for c in candidates:
        if os.path.isdir(c) and os.path.exists(os.path.join(c, "corpora", "cmudict")):
            auto_detected = c
            print_info(f"自动检测到 nltk_data: {c}")
            break

    nltk_src = ask_path("nltk_data 目录路径（留空跳过）", auto_detected)
    if not nltk_src:
        print_info("跳过 nltk_data 设置（可能导致 g2p_en 初始化失败）")
        return True

    if not os.path.isdir(nltk_src):
        print_err(f"目录不存在: {nltk_src}")
        return False

    # 复制需要的 nltk_data 文件
    required = [
        "corpora/cmudict",
        "corpora/cmudict.zip",
        "taggers/averaged_perceptron_tagger_eng",
        "taggers/averaged_perceptron_tagger.zip",
    ]
    success_count = 0
    for rel_path in required:
        src = os.path.join(nltk_src, rel_path)
        dst = os.path.join(nltk_target, rel_path)
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.isdir(src):
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
            success_count += 1
            print_ok(rel_path)
        else:
            print_info(f"跳过（不存在）: {rel_path}")

    if success_count == 0:
        print_err("未找到任何有效的 nltk_data 文件")
        print_info("请确保 nltk_data 目录包含 corpora/cmudict/ 和 taggers/averaged_perceptron_tagger_eng/")
        return False

    print_ok(f"nltk_data 设置完成（{success_count}/{len(required)} 项）")

    # NLTK 3.10+ 使用 JSON 格式，需要将 pickle 转换为 JSON
    tagger_dir = os.path.join(nltk_target, "taggers", "averaged_perceptron_tagger_eng")
    pickle_file = os.path.join(tagger_dir, "averaged_perceptron_tagger.pickle")
    if os.path.exists(pickle_file):
        print_info("转换 pickle 格式为 JSON（NLTK 3.10+ 兼容）...")
        try:
            import pickle
            import json
            data = pickle.load(open(pickle_file, 'rb'))
            json.dump(data[0], open(os.path.join(tagger_dir, "averaged_perceptron_tagger_eng.weights.json"), 'w'))
            json.dump(data[1], open(os.path.join(tagger_dir, "averaged_perceptron_tagger_eng.tagdict.json"), 'w'))
            json.dump(list(data[2]), open(os.path.join(tagger_dir, "averaged_perceptron_tagger_eng.classes.json"), 'w'))
            print_ok("pickle → JSON 转换完成")
        except Exception as e:
            print_err(f"pickle 转换失败: {e}")
            return False

    return True


def step5_install_dependencies() -> bool:
    """
    步骤 5：安装 Python 依赖
    """
    print_header("步骤 5：安装 Python 依赖")

    print_info("将安装以下 Python 包:")
    for pkg in REQUIRED_PACKAGES:
        print_info(f"  - {pkg}")

    if not ask_yes_no("是否继续安装？", True):
        print_info("跳过依赖安装")
        return True

    failed = []
    for pkg in REQUIRED_PACKAGES:
        if install_package(pkg):
            print_ok(pkg)
        else:
            print_err(pkg)
            failed.append(pkg)

    if failed:
        print()
        print_err(f"以下包安装失败 ({len(failed)} 个):")
        for pkg in failed:
            print_info(f"  {pkg}")
        print_info("请手动安装: pip install " + " ".join(failed))
        return False

    print_ok("所有依赖安装完成")
    return True


def step6_create_service_files() -> bool:
    """
    步骤 6：创建 TTS 服务端、客户端、播放器文件
    如果这些文件已存在则跳过
    """
    print_header("步骤 6：创建服务文件")

    files_created = 0

    # ---- tts_server.py ----
    tts_server_path = os.path.join(BASE_DIR, "tts_server.py")
    if not os.path.exists(tts_server_path):
        tts_server_code = f'''"""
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

# ===== 阻止 download_utils.py 模块级导入触发网络访问 =====
# melo/download_utils.py 在模块级别 import cached_path 和 huggingface_hub，
# 这两个包在被 import 时就会尝试访问网络（遥测、缓存验证等）。
# 由于我们使用 use_hf=False + 本地模型路径，这两个包永远不会被实际调用，
# 因此用 MagicMock 替换它们，彻底阻断网络请求。
#import unittest.mock
#sys.modules['cached_path'] = unittest.mock.MagicMock()
#sys.modules['huggingface_hub'] = unittest.mock.MagicMock()

import json
import datetime
import numpy as np
import soundfile as sf
from http.server import HTTPServer, BaseHTTPRequestHandler

# 将 MeloTTS 源码目录加入 Python 路径
_melotts_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "melotts")
if _melotts_src not in sys.path:
    sys.path.insert(0, _melotts_src)

_base_dir = os.path.dirname(os.path.abspath(__file__))
_audio_dir = os.path.join(_base_dir, "xiaohua", "voicebot", "audio")
_melotts_model_dir = os.path.join(_base_dir, "xiaohua", "voicebot", "model", "melotts")
os.makedirs(_audio_dir, exist_ok=True)

# 设置 NLTK 数据目录，避免 g2p_en 初始化时下载 cmudict
_nltk_data_dir = os.path.join(_base_dir, "xiaohua", "voicebot", "nltk_data")
if os.path.isdir(_nltk_data_dir):
    os.environ["NLTK_DATA"] = _nltk_data_dir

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
        raise FileNotFoundError(f"模型文件未找到: {{_melotts_model_dir}}")

    print("[TTS Server] 正在加载 MeloTTS 模型...")
    _tts_model = TTS(
        language='ZH',
        device='cpu',
        use_hf=False,
        config_path=_config_path,
        ckpt_path=_ckpt_path,
    )

    # 模型预热（编译 JIT，减少后续延迟）
    print("[TTS Server] 正在进行模型预热...")
    speaker_id = dict(_tts_model.hps.data.spk2id).get('ZH', 0)
    _tts_model.tts_to_file("预热.", speaker_id, output_path=None, quiet=True, speed=1.0)
    print("[TTS Server] 模型加载 + 预热完成")
    return _tts_model


def synthesize_text(text: str, voice: str = "female") -> list:
    """合成文本，返回生成的 WAV 文件路径列表"""
    model = _load_model()
    speaker_id = dict(model.hps.data.spk2id).get('ZH', 0)

    if voice == "male":
        sdp_ratio, noise_scale, noise_scale_w, speed = 0.5, 0.8, 1.0, 1.05
    else:
        sdp_ratio, noise_scale, noise_scale_w, speed = 0.2, 0.6, 0.8, 1.0

    sentences = _split_sentences(text)
    if not sentences:
        return []

    files = []
    for sentence in sentences:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        wav_path = os.path.join(_audio_dir, f"{{timestamp}}.wav")
        try:
            audio = model.tts_to_file(
                sentence, speaker_id,
                output_path=None, quiet=True, speed=speed,
                sdp_ratio=sdp_ratio, noise_scale=noise_scale,
                noise_scale_w=noise_scale_w,
            )
            sf.write(wav_path, audio, model.hps.data.sampling_rate)
            files.append(wav_path)
            print(f"[TTS Server] 合成完成: {{sentence[:20]}}... -> {{os.path.basename(wav_path)}}")
        except Exception as e:
            print(f"[TTS Server] 合成失败 '{{sentence[:20]}}...': {{e}}")
    return files


def _split_sentences(text: str) -> list:
    """将文本按中文标点分句"""
    import re
    parts = re.split(r'([。！？；\\n])', text)
    sentences = []
    buf = ""
    for part in parts:
        if part in '。！？；\\n':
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

    def log_message(self, format, *args):
        print(f"[TTS Server HTTP] {{args[0]}}")

    def _send_json(self, data: dict, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))

    def do_GET(self):
        if self.path == "/health":
            self._send_json({{"status": "ok", "model_loaded": _tts_model is not None}})
        else:
            self._send_json({{"error": "not found"}}, 404)

    def do_POST(self):
        if self.path == "/synthesize":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                data = json.loads(body.decode("utf-8"))
                text = data.get("text", "").strip()
                voice = data.get("voice", "female")
                if not text:
                    self._send_json({{"error": "text 不能为空"}}, 400)
                    return
                print(f"[TTS Server] 收到合成请求: voice={{voice}}, text={{text[:50]}}...")
                files = synthesize_text(text, voice)
                self._send_json({{"status": "ok", "files": files, "count": len(files)}})
            except json.JSONDecodeError:
                self._send_json({{"error": "JSON 解析失败"}}, 400)
            except Exception as e:
                print(f"[TTS Server] 合成出错: {{e}}")
                self._send_json({{"error": str(e)}}, 500)
        else:
            self._send_json({{"error": "not found"}}, 404)


class TTSServer:
    """TTS 服务管理器"""

    def __init__(self, host: str = "127.0.0.1", port: int = {TTS_SERVER_PORT}):
        self.host = host
        self.port = port
        self._server: HTTPServer = None
        self._stop_flag = False

    def run(self):
        print(f"[TTS Server] 启动于 http://{{self.host}}:{{self.port}}")
        _load_model()
        self._server = HTTPServer((self.host, self.port), TTSRequestHandler)
        self._stop_flag = False
        try:
            while not self._stop_flag:
                self._server.handle_request()
        except KeyboardInterrupt:
            pass
        finally:
            self._server.server_close()
            print("[TTS Server] 服务已关闭")

    def stop(self):
        self._stop_flag = True
        try:
            import urllib.request
            urllib.request.urlopen(f"http://{{self.host}}:{{self.port}}/health", timeout=1)
        except Exception:
            pass


if __name__ == "__main__":
    server = TTSServer()
    server.run()
'''
        with open(tts_server_path, "w", encoding="utf-8") as f:
            f.write(tts_server_code)
        print_ok(f"创建: {tts_server_path}")
        files_created += 1
    else:
        print_info(f"已存在，跳过: {tts_server_path}")

    # ---- tts_client.py ----
    tts_client_path = os.path.join(BASE_DIR, "tts_client.py")
    if not os.path.exists(tts_client_path):
        tts_client_code = f'''"""
MeloTTS 服务客户端
通过 HTTP API 调用 TTS 服务，合成语音并返回文件路径列表
"""
import json
import urllib.request
import urllib.error

TTS_SERVER_URL = "http://127.0.0.1:{TTS_SERVER_PORT}"


def check_health(timeout: float = 2.0) -> bool:
    """检查 TTS 服务是否可用"""
    try:
        req = urllib.request.Request(f"{{TTS_SERVER_URL}}/health")
        resp = urllib.request.urlopen(req, timeout=timeout)
        data = json.loads(resp.read().decode("utf-8"))
        return data.get("status") == "ok"
    except Exception:
        return False


def synthesize(text: str, voice: str = "female", timeout: float = 300.0) -> list:
    """
    调用 TTS 服务合成语音
    Args:
        text: 要合成的文本
        voice: 语音风格 ("female" 或 "male")
        timeout: 请求超时时间（秒）
    Returns:
        WAV 文件路径列表
    """
    data = json.dumps({{"text": text, "voice": voice}}).encode("utf-8")
    req = urllib.request.Request(
        f"{{TTS_SERVER_URL}}/synthesize",
        data=data,
        headers={{"Content-Type": "application/json"}},
    )
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        result = json.loads(resp.read().decode("utf-8"))
        if result.get("status") == "ok":
            return result.get("files", [])
        else:
            print(f"[TTS Client] 合成失败: {{result.get('error')}}")
            return []
    except urllib.error.URLError as e:
        print(f"[TTS Client] 连接 TTS 服务失败: {{e}}")
        return []
    except Exception as e:
        print(f"[TTS Client] 请求出错: {{e}}")
        return []
'''
        with open(tts_client_path, "w", encoding="utf-8") as f:
            f.write(tts_client_code)
        print_ok(f"创建: {tts_client_path}")
        files_created += 1
    else:
        print_info(f"已存在，跳过: {tts_client_path}")

    # ---- logger.py ----
    logger_path = os.path.join(BASE_DIR, "logger.py")
    if not os.path.exists(logger_path):
        logger_code = '''"""
简单的日志模块
"""
import os
import datetime


def log(msg: str):
    """打印带时间戳的日志"""
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}")


def close_log():
    """关闭日志（占位，保持接口兼容）"""
    pass
'''
        with open(logger_path, "w", encoding="utf-8") as f:
            f.write(logger_code)
        print_ok(f"创建: {logger_path}")
        files_created += 1
    else:
        print_info(f"已存在，跳过: {logger_path}")

    if files_created > 0:
        print_ok(f"共创建 {files_created} 个文件")
    return True


def step7_verify() -> bool:
    """
    步骤 7：验证部署
    尝试导入 melo.api 并加载模型，确认一切正常
    """
    print_header("步骤 7：验证部署")

    # 7.1 检查文件结构
    print_info("检查文件结构...")
    checks = [
        (os.path.join(MELOTTS_TARGET_DIR, "melo", "api.py"), "MeloTTS api.py"),
        (os.path.join(MELOTTS_TARGET_DIR, "melo", "models.py"), "MeloTTS models.py"),
        (os.path.join(MODEL_TARGET_DIR, "config.json"), "模型 config.json"),
        (os.path.join(MODEL_TARGET_DIR, "checkpoint.pth"), "模型 checkpoint.pth"),
        (os.path.join(BASE_DIR, "tts_server.py"), "TTS 服务端"),
        (os.path.join(BASE_DIR, "tts_client.py"), "TTS 客户端"),
    ]
    all_ok = True
    for path, desc in checks:
        if os.path.exists(path):
            print_ok(desc)
        else:
            print_err(f"{desc}: 文件不存在 ({path})")
            all_ok = False

    if not all_ok:
        print_err("文件结构检查未通过，请确认前面的步骤已正确执行")
        return False

    # 7.2 尝试导入 melo.api
    print_info("\n尝试导入 melo.api（不加载模型）...")
    sys.path.insert(0, MELOTTS_TARGET_DIR)
    try:
        import melo.api
        print_ok("melo.api 模块导入成功")
    except ImportError as e:
        print_err(f"melo.api 导入失败: {e}")
        print_info("请检查是否已安装所有依赖: torch, librosa, soundfile, numpy 等")
        return False
    except Exception as e:
        print_err(f"melo.api 导入异常: {e}")
        return False

    # 7.3 验证依赖包
    print_info("\n检查关键依赖包...")
    key_packages = {
        "torch": "PyTorch",
        "jieba": "jieba 分词",
        "pypinyin": "pypinyin 拼音",
        "cn2an": "cn2an 数字转换",
        "soundfile": "soundfile 音频",
        "librosa": "librosa 音频",
        "numpy": "NumPy",
        "scipy": "SciPy",
    }
    for pkg, desc in key_packages.items():
        try:
            importlib.import_module(pkg)
            print_ok(desc)
        except ImportError:
            print_err(f"{desc} ({pkg}) 未安装")
            all_ok = False

    if not all_ok:
        return False

    # 7.4 尝试加载模型（可选，耗时较长）
    print()
    if ask_yes_no("是否尝试加载模型进行完整验证？(需要约 15-30 秒，首次需要 JIT 编译)", False):
        print_info("正在加载模型...")
        os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
        os.environ["OMP_NUM_THREADS"] = "4"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        try:
            from melo.api import TTS
            import torch
            torch.set_num_threads(4)

            config_path = os.path.join(MODEL_TARGET_DIR, "config.json")
            ckpt_path = os.path.join(MODEL_TARGET_DIR, "checkpoint.pth")

            model = TTS(
                language='ZH', device='cpu', use_hf=False,
                config_path=config_path, ckpt_path=ckpt_path,
            )
            print_ok("模型加载成功")

            # 快速合成测试
            print_info("正在合成测试文本...")
            speaker_id = dict(model.hps.data.spk2id).get('ZH', 0)
            audio = model.tts_to_file(
                "你好世界。", speaker_id,
                output_path=None, quiet=True, speed=1.0,
            )
            print_ok(f"合成测试成功，音频长度: {len(audio) / model.hps.data.sampling_rate:.2f} 秒")

            # 保存测试文件
            test_path = os.path.join(AUDIO_OUTPUT_DIR, "test_hello.wav")
            import soundfile as sf
            sf.write(test_path, audio, model.hps.data.sampling_rate)
            print_ok(f"测试音频已保存: {test_path}")

        except Exception as e:
            print_err(f"模型验证失败: {e}")
            import traceback
            traceback.print_exc()
            return False

    return True


# ============================================================
# 主流程
# ============================================================

def main():
    print_header("MeloTTS 语音合成 — 一键部署工具")
    print_info(f"目标目录: {BASE_DIR}")
    print_info(f"部署时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 环境检查
    if not check_python_version():
        sys.exit(1)
    if not check_pip():
        sys.exit(1)

    # 步骤 1：定位源码
    src_dir, melo_dir = step1_locate_source()
    if not src_dir:
        print_err("无法定位 MeloTTS 源码，部署终止")
        sys.exit(1)

    # 步骤 2：定位模型
    model_dir, config_override = step2_locate_model()
    if not model_dir:
        print_err("无法定位模型文件，部署终止")
        sys.exit(1)

    # 步骤 3：复制源码
    if not step3_copy_source(src_dir):
        print_err("复制源码失败")
        sys.exit(1)

    # 步骤 4：复制模型文件
    if not step4_copy_model(model_dir, config_override):
        print_err("复制模型文件失败")
        sys.exit(1)

    # 步骤 4.5：设置 nltk_data（避免 g2p_en 初始化时下载 cmudict）
    if not step4b_setup_nltk_data():
        print_err("nltk_data 设置失败")
        sys.exit(1)

    # 步骤 5：安装依赖
    if not step5_install_dependencies():
        print_err("依赖安装未完全成功，请检查后重试")
        # 不终止，允许继续

    # 步骤 6：创建服务文件
    if not step6_create_service_files():
        print_err("创建服务文件失败")
        sys.exit(1)

    # 步骤 7：验证
    if not step7_verify():
        print_err("验证未通过，请检查错误信息")
        sys.exit(1)

    # 完成
    print_header("部署完成！")
    print_info("文件结构:")
    print_info(f"  MeloTTS 源码: {MELOTTS_TARGET_DIR}/melo/")
    print_info(f"  模型文件:     {MODEL_TARGET_DIR}/")
    print_info(f"  音频输出:     {AUDIO_OUTPUT_DIR}/")
    print_info(f"  TTS 服务端:   {os.path.join(BASE_DIR, 'tts_server.py')}")
    print_info(f"  TTS 客户端:   {os.path.join(BASE_DIR, 'tts_client.py')}")
    print()
    print_info("后续使用:")
    print_info("  1. 启动 TTS 服务:  python tts_server.py")
    print_info("  2. 测试合成接口:  curl -X POST http://127.0.0.1:10096/synthesize")
    print_info('       -H "Content-Type: application/json"')
    print_info('       -d \'{"text":"你好世界","voice":"female"}\'')
    print_info("  3. 健康检查:      curl http://127.0.0.1:10096/health")


if __name__ == "__main__":
    main()