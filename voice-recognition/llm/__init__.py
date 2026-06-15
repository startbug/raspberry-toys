"""LLM 服务提供层

提供统一的 LLM 调用接口，支持多种大语言模型提供者。
通过工厂模式实现提供者的动态注册和切换。

使用示例::

    from llm import LLMProviderFactory

    # 从配置创建提供者
    provider = LLMProviderFactory.create(config["llm"])

    # 同步对话
    response = provider.chat([{"role": "user", "content": "你好"}])

    # 流式对话
    for chunk in provider.chat_stream([{"role": "user", "content": "你好"}]):
        print(chunk, end="")

    # 健康检查
    if provider.is_available():
        print("服务可用")
"""

from .base_provider import BaseLLMProvider
from .deepseek_provider import DeepSeekProvider
from .provider_factory import LLMProviderFactory

__all__ = [
    "BaseLLMProvider",
    "DeepSeekProvider",
    "LLMProviderFactory",
]
