"""DeepSeek LLM 提供者实现

基于 OpenAI SDK 实现 DeepSeek API 的同步对话、流式对话和健康检查。
"""

import logging
from typing import Dict, Generator, List, Optional

from openai import APIError, APITimeoutError, OpenAI, RateLimitError

from .base_provider import BaseLLMProvider


class DeepSeekProvider(BaseLLMProvider):
    """DeepSeek LLM 提供者

    使用 OpenAI SDK 与 DeepSeek API 交互，支持同步对话和流式对话。
    所有异常均在内部消化，不向调用方抛出。

    Attributes:
        client: OpenAI 客户端实例
        api_key: API 密钥
        base_url: API 基础地址
    """

    def __init__(self, config: dict) -> None:
        """初始化 DeepSeek 提供者

        Args:
            config: DeepSeek 配置字典，需包含以下键：
                - api_key: API 密钥
                - base_url: API 基础地址（默认 https://api.deepseek.com）
                - model: 模型名称（默认 deepseek-chat）
                - temperature: 生成温度（可选，默认 0.7）
                - max_tokens: 最大 token 数（可选，默认 2048）
                - timeout: 超时时间秒数（可选，默认 30）
        """
        super().__init__(config)

        self.api_key: str = config.get("api_key", "")
        self.base_url: str = config.get("base_url", "https://api.deepseek.com")

        try:
            self.client: OpenAI = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
            self.logger.info(
                "DeepSeek 客户端初始化成功: base_url=%s", self.base_url
            )
        except Exception as e:
            self.logger.error("DeepSeek 客户端初始化失败: %s", e)
            self.client = None  # type: ignore[assignment]

    def chat(self, messages: List[Dict[str, str]]) -> Optional[str]:
        """同步对话

        向 DeepSeek API 发送消息并返回完整的模型响应。

        Args:
            messages: 消息列表，每条消息为包含 role 和 content 的字典

        Returns:
            模型生成的文本内容；发生任何异常时返回 None
        """
        if not self.client:
            self.logger.error("DeepSeek 客户端未初始化，无法发起对话")
            return None

        self.logger.debug("发起同步对话，消息数: %d", len(messages))

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            content: Optional[str] = response.choices[0].message.content
            self.logger.debug("同步对话完成，响应长度: %d", len(content) if content else 0)
            return content

        except APITimeoutError:
            self.logger.error(
                "DeepSeek API 请求超时（%d秒），模型: %s",
                self.timeout,
                self.model,
            )
            return None
        except RateLimitError:
            self.logger.error("DeepSeek API 请求被限流，请稍后重试")
            return None
        except APIError as e:
            self.logger.error("DeepSeek API 错误: status=%s, message=%s", e.status_code, e.message)
            return None
        except Exception as e:
            self.logger.error("DeepSeek 同步对话未知异常: %s", e)
            return None

    def chat_stream(self, messages: List[Dict[str, str]]) -> Generator[str, None, None]:
        """流式对话

        向 DeepSeek API 发送消息并以生成器形式逐块返回模型响应。

        Args:
            messages: 消息列表，每条消息为包含 role 和 content 的字典

        Yields:
            模型生成的文本片段；发生异常时不产生任何内容
        """
        if not self.client:
            self.logger.error("DeepSeek 客户端未初始化，无法发起流式对话")
            return

        self.logger.debug("发起流式对话，消息数: %d", len(messages))

        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True,
            )

            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content

        except APITimeoutError:
            self.logger.error(
                "DeepSeek API 流式请求超时（%d秒），模型: %s",
                self.timeout,
                self.model,
            )
        except RateLimitError:
            self.logger.error("DeepSeek API 流式请求被限流，请稍后重试")
        except APIError as e:
            self.logger.error("DeepSeek API 流式错误: status=%s, message=%s", e.status_code, e.message)
        except Exception as e:
            self.logger.error("DeepSeek 流式对话未知异常: %s", e)

    def is_available(self) -> bool:
        """健康检查

        通过调用 models.list() 接口验证 API 连通性和密钥有效性。

        Returns:
            True 表示服务可用，False 表示不可用
        """
        if not self.client:
            self.logger.warning("DeepSeek 客户端未初始化，健康检查失败")
            return False

        try:
            self.client.models.list()
            self.logger.info("DeepSeek API 健康检查通过")
            return True
        except APITimeoutError:
            self.logger.error("DeepSeek 健康检查超时")
            return False
        except RateLimitError:
            self.logger.warning("DeepSeek 健康检查被限流，但服务可达")
            return True
        except APIError as e:
            self.logger.error("DeepSeek 健康检查失败: status=%s, message=%s", e.status_code, e.message)
            return False
        except Exception as e:
            self.logger.error("DeepSeek 健康检查未知异常: %s", e)
            return False
