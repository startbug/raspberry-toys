"""LLM 提供者抽象基类

定义所有 LLM 提供者必须实现的接口，包括同步对话、流式对话和健康检查。
"""

import logging
from abc import ABC, abstractmethod
from typing import Dict, Generator, List, Optional


class BaseLLMProvider(ABC):
    """LLM 提供者抽象基类

    所有 LLM 提供者（如 DeepSeek、通义千问、智谱 GLM 等）都必须继承此类
    并实现 chat、chat_stream 和 is_available 方法。

    Attributes:
        model: 模型名称
        temperature: 生成温度，控制随机性
        max_tokens: 最大生成 token 数
        timeout: 请求超时时间（秒）
        logger: 日志记录器
    """

    def __init__(self, config: dict) -> None:
        """初始化 LLM 提供者

        Args:
            config: 提供者配置字典，需包含以下键：
                - model: 模型名称
                - temperature: 生成温度（可选，默认 0.7）
                - max_tokens: 最大 token 数（可选，默认 2048）
                - timeout: 超时时间秒数（可选，默认 30）
        """
        self.model: str = config.get("model", "")
        self.temperature: float = float(config.get("temperature", 0.7))
        self.max_tokens: int = int(config.get("max_tokens", 2048))
        self.timeout: int = int(config.get("timeout", 30))
        self.logger: logging.Logger = logging.getLogger(self.__class__.__name__)

        self.logger.info(
            "初始化 LLM 提供者: model=%s, temperature=%.2f, "
            "max_tokens=%d, timeout=%d",
            self.model,
            self.temperature,
            self.max_tokens,
            self.timeout,
        )

    @abstractmethod
    def chat(self, messages: List[Dict[str, str]]) -> Optional[str]:
        """同步对话

        Args:
            messages: 消息列表，每条消息为包含 role 和 content 的字典，
                     例如 [{"role": "user", "content": "你好"}]

        Returns:
            模型生成的文本内容；发生异常时返回 None
        """

    @abstractmethod
    def chat_stream(self, messages: List[Dict[str, str]]) -> Generator[str, None, None]:
        """流式对话

        Args:
            messages: 消息列表，格式同 chat 方法

        Yields:
            模型生成的文本片段；发生异常时不产生任何内容
        """

    @abstractmethod
    def is_available(self) -> bool:
        """健康检查

        Returns:
            True 表示服务可用，False 表示不可用
        """
