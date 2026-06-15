"""实时语音识别助手 - 主入口脚本

基于 Vosk 离线 ASR + DeepSeek LLM 的语音助手系统。
支持优雅降级：数据库或 LLM 不可用时退化为纯语音识别工具。
"""

import argparse
import json
import signal
import sys
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

import yaml

# ─────────────────────────────────────────────────────────────
# 第三方依赖延迟导入（支持降级）
# ─────────────────────────────────────────────────────────────
try:
    import vosk
    _VOSK_AVAILABLE = True
except ImportError:
    vosk = None  # type: ignore[assignment]
    _VOSK_AVAILABLE = False

try:
    import pyaudio
    _PYAUDIO_AVAILABLE = True
except ImportError:
    pyaudio = None  # type: ignore[assignment]
    _PYAUDIO_AVAILABLE = False

from db import DatabasePool, Repository
from llm import LLMProviderFactory
from conversation import ConversationManager

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# 全局状态：用于信号处理中的优雅退出
# ─────────────────────────────────────────────────────────────
_running: bool = True
_audio_stream: Optional[object] = None
_audio_interface: Optional[object] = None
_db_pool: Optional[DatabasePool] = None


# ─────────────────────────────────────────────────────────────
# 配置加载
# ─────────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典；文件不存在或解析失败时返回空字典

    Raises:
        SystemExit: 配置文件解析出错时退出程序
    """
    path = Path(config_path)
    if not path.exists():
        # 尝试在脚本同级目录查找
        script_dir = Path(__file__).parent
        fallback = script_dir / "config.yaml"
        if fallback.exists():
            path = fallback
            print(f"[警告] 找不到 {config_path}，使用 {fallback}")
        else:
            print(f"[警告] 配置文件 {config_path} 不存在，将使用默认值运行")
            return {}

    try:
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
        print(f"[信息] 已加载配置文件：{path}")
        return config
    except yaml.YAMLError as e:
        print(f"[错误] 配置文件解析失败：{e}", file=sys.stderr)
        sys.exit(1)
    except OSError as e:
        print(f"[错误] 配置文件读取失败：{e}", file=sys.stderr)
        sys.exit(1)


# ─────────────────────────────────────────────────────────────
# 日志配置
# ─────────────────────────────────────────────────────────────

def setup_logging(log_config: dict) -> None:
    """根据配置初始化日志系统

    配置根 Logger 的格式、级别，并添加：
    - StreamHandler：输出到控制台
    - RotatingFileHandler：输出到滚动日志文件（如果配置了 file 路径）

    Args:
        log_config: config.yaml 中 logging 节对应的字典
    """
    level_name: str = log_config.get("level", "INFO").upper()
    level: int = getattr(logging, level_name, logging.INFO)
    fmt: str = log_config.get(
        "format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    formatter = logging.Formatter(fmt)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # 避免重复添加 handler（热重载场景）
    if root_logger.handlers:
        root_logger.handlers.clear()

    # 控制台输出
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    root_logger.addHandler(console_handler)

    # 文件滚动输出
    log_file: Optional[str] = log_config.get("file")
    if log_file:
        log_path = Path(log_file)
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            max_bytes: int = int(log_config.get("max_bytes", 10 * 1024 * 1024))  # 默认 10MB
            backup_count: int = int(log_config.get("backup_count", 5))
            file_handler = RotatingFileHandler(
                log_path,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            file_handler.setLevel(level)
            root_logger.addHandler(file_handler)
            # 此时 logger 尚未初始化，直接 print 告知用户
            print(f"[信息] 日志文件：{log_path}，最大 {max_bytes // 1024 // 1024}MB × {backup_count} 份")
        except OSError as e:
            print(f"[警告] 无法创建日志文件 {log_file}：{e}，仅输出到控制台", file=sys.stderr)


# ─────────────────────────────────────────────────────────────
# 命令行参数
# ─────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """解析命令行参数

    支持的参数：
    - --config：配置文件路径（默认 config.yaml）
    - --device：PyAudio 设备索引，覆盖配置文件（默认 None 即系统默认设备）
    - --model：Vosk 模型路径，覆盖配置文件

    Returns:
        解析后的命名空间对象
    """
    parser = argparse.ArgumentParser(
        description="实时语音识别助手（Vosk + DeepSeek）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法：
  python realtime_asr.py
  python realtime_asr.py --config /etc/voice-assistant/config.yaml
  python realtime_asr.py --device 1
  python realtime_asr.py --model /home/pi/models/vosk-model-cn-0.22
        """,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        metavar="PATH",
        help="配置文件路径（默认：config.yaml）",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=None,
        metavar="INDEX",
        help="PyAudio 音频输入设备索引（覆盖配置文件，默认使用系统默认设备）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        metavar="PATH",
        help="Vosk 模型目录路径（覆盖配置文件）",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="列出所有可用音频输入设备后退出",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────
# 辅助功能
# ─────────────────────────────────────────────────────────────

def list_audio_devices() -> None:
    """打印所有可用的 PyAudio 音频输入设备

    用于 --list-devices 参数，帮助用户确认设备索引。
    """
    if not _PYAUDIO_AVAILABLE:
        print("[错误] PyAudio 未安装，无法列出设备", file=sys.stderr)
        return

    pa = pyaudio.PyAudio()
    try:
        count = pa.get_device_count()
        print(f"共找到 {count} 个音频设备：")
        for i in range(count):
            info = pa.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                print(
                    f"  [{i}] {info['name']}  "
                    f"输入通道数: {info['maxInputChannels']}  "
                    f"默认采样率: {int(info['defaultSampleRate'])} Hz"
                )
    finally:
        pa.terminate()


def _cleanup(audio_stream: Optional[object], audio_interface: Optional[object], db_pool: Optional[DatabasePool]) -> None:
    """清理所有资源

    按顺序关闭音频流、PyAudio 实例和数据库连接池。
    每步均捕获异常，确保全部资源都被尝试关闭。

    Args:
        audio_stream: PyAudio 音频流对象
        audio_interface: PyAudio 实例
        db_pool: 数据库连接池
    """
    logger.info("开始清理资源...")

    # 关闭音频流
    if audio_stream is not None:
        try:
            audio_stream.stop_stream()  # type: ignore[attr-defined]
            audio_stream.close()  # type: ignore[attr-defined]
            logger.info("音频流已关闭")
        except Exception as e:
            logger.warning("关闭音频流时出现异常：%s", e)

    # 关闭 PyAudio
    if audio_interface is not None:
        try:
            audio_interface.terminate()  # type: ignore[attr-defined]
            logger.info("PyAudio 已终止")
        except Exception as e:
            logger.warning("终止 PyAudio 时出现异常：%s", e)

    # 关闭数据库连接池
    if db_pool is not None:
        try:
            db_pool.close()
            logger.info("数据库连接池已关闭")
        except Exception as e:
            logger.warning("关闭数据库连接池时出现异常：%s", e)

    logger.info("资源清理完成")


# ─────────────────────────────────────────────────────────────
# 组件初始化
# ─────────────────────────────────────────────────────────────

def _init_database(config: dict) -> Optional[DatabasePool]:
    """初始化数据库连接池

    失败时返回 None，系统降级运行（内存模式）。

    Args:
        config: 完整配置字典

    Returns:
        DatabasePool 实例；失败返回 None
    """
    db_config = config.get("database")
    if not db_config:
        logger.info("配置中无 database 节，跳过数据库初始化，将以内存模式运行")
        return None

    try:
        pool = DatabasePool(db_config)
        if pool.is_available():
            logger.info("数据库连接池初始化成功且可用")
            return pool
        else:
            logger.warning("数据库连接池创建但不可用，将以内存模式运行")
            return None
    except Exception as e:
        logger.warning("数据库初始化失败，将以内存模式运行：%s", e)
        return None


def _init_llm(config: dict) -> Optional[object]:
    """初始化 LLM 提供者

    失败时返回 None，系统降级为纯 ASR 模式。

    Args:
        config: 完整配置字典

    Returns:
        BaseLLMProvider 实例；失败返回 None
    """
    llm_config = config.get("llm")
    if not llm_config:
        logger.info("配置中无 llm 节，将以纯 ASR 模式运行")
        return None

    try:
        provider = LLMProviderFactory.create(llm_config)
        if provider is not None:
            logger.info("LLM 提供者初始化成功：%s", llm_config.get("provider", "未知"))
        else:
            logger.warning("LLM 提供者初始化失败，将以纯 ASR 模式运行")
        return provider
    except Exception as e:
        logger.warning("LLM 初始化异常，将以纯 ASR 模式运行：%s", e)
        return None


def _init_vosk(model_path: str) -> Optional[object]:
    """加载 Vosk 语音识别模型

    模型加载可能耗时数十秒，会打印进度提示。

    Args:
        model_path: Vosk 模型目录路径

    Returns:
        vosk.Model 实例；失败返回 None
    """
    if not _VOSK_AVAILABLE:
        logger.error("vosk 未安装，请运行：pip install vosk")
        return None

    path = Path(model_path)
    if not path.exists() or not path.is_dir():
        logger.error("Vosk 模型路径不存在或不是目录：%s", model_path)
        logger.error("请从 https://alphacephei.com/vosk/models 下载中文模型")
        return None

    logger.info("正在加载 Vosk 模型：%s（可能需要数十秒，请稍候...）", model_path)
    try:
        # 关闭 vosk 内部的冗余日志
        vosk.SetLogLevel(-1)
        model = vosk.Model(str(path))
        logger.info("Vosk 模型加载完成")
        return model
    except Exception as e:
        logger.error("Vosk 模型加载失败：%s", e)
        return None


def _init_pyaudio(
    device_index: Optional[int],
    sample_rate: int,
    frame_size: int,
) -> tuple:
    """初始化 PyAudio 音频输入流

    Args:
        device_index: 音频设备索引，None 表示使用系统默认设备
        sample_rate: 采样率（Hz），应与 Vosk 模型匹配（一般为 16000）
        frame_size: 每次读取的帧大小（采样点数）

    Returns:
        (PyAudio 实例, 音频流) 的元组；失败时两者均为 None

    Raises:
        SystemExit: 当 PyAudio 不可用时退出程序
    """
    if not _PYAUDIO_AVAILABLE:
        logger.error("pyaudio 未安装，请运行：pip install pyaudio")
        sys.exit(1)

    pa = pyaudio.PyAudio()

    # 验证设备索引
    if device_index is not None:
        device_count = pa.get_device_count()
        if device_index >= device_count or device_index < 0:
            logger.error(
                "指定的音频设备索引 %d 无效（共有 %d 个设备，索引范围 0~%d）",
                device_index,
                device_count,
                device_count - 1,
            )
            logger.error("请使用 --list-devices 参数查看可用设备")
            pa.terminate()
            sys.exit(1)

        # 检查是否为输入设备
        device_info = pa.get_device_info_by_index(device_index)
        if device_info.get("maxInputChannels", 0) < 1:
            logger.error(
                "设备 [%d] %s 不支持音频输入（maxInputChannels=0）",
                device_index,
                device_info.get("name", "未知"),
            )
            pa.terminate()
            sys.exit(1)

        logger.info(
            "使用音频设备 [%d]: %s，采样率 %d Hz，帧大小 %d",
            device_index,
            device_info.get("name", "未知"),
            sample_rate,
            frame_size,
        )
    else:
        logger.info("使用系统默认音频输入设备，采样率 %d Hz，帧大小 %d", sample_rate, frame_size)

    try:
        stream = pa.open(
            format=pyaudio.paInt16,          # 16-bit PCM
            channels=1,                       # 单声道
            rate=sample_rate,                 # 采样率
            input=True,
            frames_per_buffer=frame_size,
            input_device_index=device_index,  # None 时自动选择默认设备
        )
        logger.info("音频输入流已打开")
        return pa, stream
    except OSError as e:
        logger.error("打开音频输入流失败：%s", e)
        logger.error("请检查麦克风是否正确连接，或使用 --list-devices 查看可用设备")
        pa.terminate()
        sys.exit(1)
    except Exception as e:
        logger.error("初始化音频流时发生未知错误：%s", e)
        pa.terminate()
        sys.exit(1)


# ─────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────

def main() -> None:
    """程序主入口

    执行流程：
    1. 解析命令行参数
    2. 加载配置文件
    3. 配置日志系统
    4. 初始化各组件（DB、LLM、ConversationManager）
    5. 初始化 Vosk 模型和 PyAudio 音频流
    6. 注册信号处理器（SIGINT / SIGTERM）
    7. 进入主循环：读取音频帧 → Vosk 识别 → 有最终结果时调用 LLM
    8. 退出时清理所有资源
    """
    global _running, _audio_stream, _audio_interface, _db_pool

    # ── 1. 解析参数 ──────────────────────────────────────────
    args = parse_args()

    # 处理 --list-devices 特殊参数
    if args.list_devices:
        list_audio_devices()
        sys.exit(0)

    # ── 2. 加载配置 ──────────────────────────────────────────
    config = load_config(args.config)

    # ── 3. 配置日志 ──────────────────────────────────────────
    log_config = config.get("logging", {})
    setup_logging(log_config)
    logger.info("=" * 60)
    logger.info("实时语音识别助手启动")
    logger.info("配置文件：%s", args.config)

    # ── 4. 初始化各组件 ──────────────────────────────────────
    # 数据库（失败则 None，降级内存模式）
    _db_pool = _init_database(config)

    # LLM（失败则 None，降级纯 ASR 模式）
    llm_provider = _init_llm(config)

    # 会话管理器
    logger.info("正在初始化会话管理器...")
    try:
        conversation_manager = ConversationManager(
            config=config,
            db_pool=_db_pool,
            llm_provider=llm_provider,
        )
    except Exception as e:
        logger.error("会话管理器初始化失败：%s", e, exc_info=True)
        sys.exit(1)

    # ── 5. 初始化 ASR 组件 ───────────────────────────────────
    asr_config = config.get("asr", {})

    # 模型路径：命令行参数优先于配置文件
    model_path: str = args.model or asr_config.get(
        "model_path", "/home/pi/models/vosk-model-cn-0.22"
    )
    # 设备索引：命令行参数优先于配置文件
    device_index: Optional[int] = (
        args.device if args.device is not None
        else asr_config.get("device_index")
    )
    sample_rate: int = int(asr_config.get("sample_rate", 16000))
    # 帧大小：0.5 秒音频帧，即 sample_rate / 2
    frame_size: int = sample_rate // 2  # 8000 采样点 @16kHz

    # 加载 Vosk 模型（必须成功，否则退出）
    vosk_model = _init_vosk(model_path)
    if vosk_model is None:
        logger.error("Vosk 模型加载失败，程序无法继续运行")
        sys.exit(1)

    # 创建 Vosk 识别器
    try:
        recognizer = vosk.KaldiRecognizer(vosk_model, sample_rate)
        recognizer.SetMaxAlternatives(0)  # 只返回最优结果
        recognizer.SetWords(False)         # 不返回逐词时间戳（降低开销）
        logger.info("Vosk 识别器已创建，采样率 %d Hz", sample_rate)
    except Exception as e:
        logger.error("创建 Vosk 识别器失败：%s", e)
        sys.exit(1)

    # 初始化 PyAudio
    _audio_interface, _audio_stream = _init_pyaudio(device_index, sample_rate, frame_size)

    # ── 6. 注册信号处理 ──────────────────────────────────────
    def _signal_handler(signum: int, frame: object) -> None:
        """处理 SIGINT / SIGTERM 信号，触发优雅退出"""
        global _running
        sig_name = signal.Signals(signum).name if hasattr(signal, "Signals") else str(signum)
        logger.info("收到信号 %s，正在优雅退出...", sig_name)
        _running = False

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # ── 7. 打印运行模式摘要 ──────────────────────────────────
    mode_parts = []
    if _db_pool is None:
        mode_parts.append("内存模式（无数据库）")
    else:
        mode_parts.append("数据库模式")
    if llm_provider is None:
        mode_parts.append("纯 ASR 模式（无 LLM）")
    else:
        mode_parts.append(f"LLM={config.get('llm', {}).get('provider', '未知')}")

    logger.info("运行模式：%s", " | ".join(mode_parts))
    logger.info("按 Ctrl+C 退出")
    logger.info("=" * 60)
    logger.info("开始监听麦克风输入，请说话...")

    # ── 8. 主循环 ────────────────────────────────────────────
    try:
        while _running:
            try:
                # 读取音频帧（阻塞式，最多等待一帧时长）
                audio_data: bytes = _audio_stream.read(  # type: ignore[attr-defined]
                    frame_size, exception_on_overflow=False
                )
            except OSError as e:
                logger.warning("读取音频数据时出现 I/O 错误：%s", e)
                continue
            except Exception as e:
                logger.error("读取音频数据时发生未知错误：%s", e)
                continue

            # 送入 Vosk 识别
            try:
                has_final: bool = recognizer.AcceptWaveform(audio_data)
            except Exception as e:
                logger.error("Vosk 识别时发生错误：%s", e)
                continue

            if has_final:
                # ── 最终识别结果 ──────────────────────────────
                try:
                    result_json = recognizer.Result()
                    result_dict: dict = json.loads(result_json)
                    text: str = result_dict.get("text", "").strip()
                except (json.JSONDecodeError, Exception) as e:
                    logger.error("解析 Vosk 识别结果失败：%s", e)
                    continue

                if not text:
                    # 空结果（静音或噪音），跳过
                    continue

                logger.info("识别结果：%s", text)

                # 调用会话管理器（内部已做异常保护）
                reply: str = conversation_manager.process_input(text)

                if reply:
                    print(f"\n[用户] {text}")
                    print(f"[助手] {reply}\n")
                    logger.debug("完整回复：%s", reply)
            else:
                # ── 部分识别结果（实时反馈，可选）──────────────
                try:
                    partial_json = recognizer.PartialResult()
                    partial_dict: dict = json.loads(partial_json)
                    partial_text: str = partial_dict.get("partial", "").strip()
                except Exception:
                    partial_text = ""

                if partial_text:
                    # 使用回车覆盖上一行，实现实时显示效果
                    print(f"\r[识别中] {partial_text:<60}", end="", flush=True)

    except KeyboardInterrupt:
        # signal handler 会设置 _running=False，此处为双重保障
        logger.info("收到键盘中断，退出主循环")
    finally:
        # ── 9. 清理资源 ──────────────────────────────────────
        _cleanup(_audio_stream, _audio_interface, _db_pool)
        logger.info("语音助手已退出")


if __name__ == "__main__":
    main()
