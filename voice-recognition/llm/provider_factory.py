"""LLM 提供者工厂

使用工厂模式管理 LLM 提供者的创建、注册和获取。
支持运行时动态注册新的提供者实现。
"""

import logging
from typing import Dict, Optional, Type

from .base_provider import BaseLLMProvider
from .deepseek_provider import DeepSeekProvider

logger: logging.Logger = logging.getLogger(__name__)


class LLMProviderFactory:
    """LLM 提供者工厂

    负责根据配置创建对应的 LLM 提供者实例，并管理提供者的注册表。
    支持运行时通过 register_provider 方法注册新的提供者。

    预留扩展位：
        - qwen: 通义千问
        - glm: 智谱 GLM

    Attributes:
        _PROVIDER_REGISTRY: 已注册的提供者映射表
        _current_instance: 当前使用的提供者实例
    """

    _PROVIDER_REGISTRY: Dict[str, Type[BaseLLMProvider]] = {
        "deepseek": DeepSeekProvider,
        # 预留扩展位
        # "qwen": QwenProvider,
        # "glm": GLMProvider,
    }

    _current_instance: Optional[BaseLLMProvider] = None

    @classmethod
    def create(cls, llm_config: dict) -> Optional[BaseLLMProvider]:
        """根据配置创建 LLM 提供者实例

        从 llm_config 中读取 provider 字段确定使用哪个提供者，
        然后从对应的子配置中提取参数创建实例。

        Args:
            llm_config: LLM 配置字典，需包含：
                - provider: 提供者名称（如 "deepseek"）
                - <provider_name>: 该提供者的专属配置字典

        Returns:
            创建成功的提供者实例；失败时返回 None

        Example:
            config = {
                "provider": "deepseek",
                "deepseek": {
                    "api_key": "sk-xxx",
                    "base_url": "https://api.deepseek.com",
                    "model": "deepseek-chat",
                    "temperature": 0.7,
                    "max_tokens": 2048,
                    "timeout": 30,
                }
            }
            provider = LLMProviderFactory.create(config)
        """
        provider_name: Optional[str] = llm_config.get("provider")

        if not provider_name:
            logger.error("LLM 配置中缺少 provider 字段")
            return None

        provider_name = provider_name.lower()

        if provider_name not in cls._PROVIDER_REGISTRY:
            logger.error(
                "未知的 LLM 提供者: %s，已注册: %s",
                provider_name,
                list(cls._PROVIDER_REGISTRY.keys()),
            )
            return None

        # 提取该提供者的专属配置
        provider_config: dict = llm_config.get(provider_name, {})

        if not provider_config:
            logger.warning("LLM 配置中缺少 %s 的专属配置，将使用默认值", provider_name)

        provider_class: Type[BaseLLMProvider] = cls._PROVIDER_REGISTRY[provider_name]

        try:
            instance: BaseLLMProvider = provider_class(provider_config)
            cls._current_instance = instance
            logger.info("成功创建 LLM 提供者: %s", provider_name)
            return instance
        except Exception as e:
            logger.error("创建 LLM 提供者 %s 失败: %s", provider_name, e)
            return None

    @classmethod
    def get_current(cls) -> Optional[BaseLLMProvider]:
        """获取当前正在使用的 LLM 提供者实例

        Returns:
            当前的提供者实例；未创建过时返回 None
        """
        if cls._current_instance is None:
            logger.warning("尚未创建任何 LLM 提供者实例")
        return cls._current_instance

    @classmethod
    def register_provider(cls, name: str, provider_class: Type[BaseLLMProvider]) -> None:
        """运行时注册新的 LLM 提供者

        允许在不修改源码的情况下动态添加新的提供者实现。
        注册后即可通过 create 方法使用。

        Args:
            name: 提供者名称（小写，用于配置中的 provider 字段）
            provider_class: 提供者类，必须继承 BaseLLMProvider

        Raises:
            TypeError: 当 provider_class 不是 BaseLLMProvider 的子类时
        """
        if not issubclass(provider_class, BaseLLMProvider):
            raise TypeError(
                f"提供者类 {provider_class.__name__} 必须继承 BaseLLMProvider"
            )

        name = name.lower()
        cls._PROVIDER_REGISTRY[name] = provider_class
        logger.info("已注册 LLM 提供者: %s -> %s", name, provider_class.__name__)
