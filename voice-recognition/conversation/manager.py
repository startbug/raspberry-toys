"""会话管理器 - 核心调度模块"""

import logging
import re
from typing import Optional, List, Dict

from .models import Message, Session, Persona
from db import DatabasePool, Repository
from llm import LLMProviderFactory, BaseLLMProvider

logger = logging.getLogger(__name__)


class ConversationManager:
    """会话管理器

    负责：上下文组装、LLM 调用、会话持久化、多会话隔离、人设切换。
    核心原则：process_input() 绝不抛异常到外层，保证 ASR 主循环不中断。
    """

    def __init__(
        self,
        config: dict,
        db_pool: Optional[DatabasePool] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
    ) -> None:
        """初始化

        Args:
            config: 完整配置字典
            db_pool: 数据库连接池（None 时退化为内存模式）
            llm_provider: LLM 提供者（None 时退化为纯 ASR 模式）
        """
        self._config = config
        self._conversation_config: dict = config.get("conversation", {})

        # 上下文与历史限制
        self._max_context_tokens: int = int(
            self._conversation_config.get("max_context_tokens", 4096)
        )
        self._max_history_messages: int = int(
            self._conversation_config.get("max_history_messages", 50)
        )
        self._default_persona_id: int = int(
            self._conversation_config.get("default_persona_id", 1)
        )

        # 数据库层
        self._db_pool: Optional[DatabasePool] = db_pool
        self._repository: Optional[Repository] = None
        if db_pool is not None:
            try:
                self._repository = Repository(db_pool)
                logger.info("会话管理器：数据库仓库已初始化")
            except Exception as e:
                logger.warning("会话管理器：数据库仓库初始化失败，退化为内存模式：%s", e)
                self._repository = None

        # LLM 层
        self._llm_provider: Optional[BaseLLMProvider] = llm_provider
        if llm_provider is None:
            # 尝试从配置创建
            llm_config: Optional[dict] = config.get("llm")
            if llm_config:
                try:
                    self._llm_provider = LLMProviderFactory.create(llm_config)
                    if self._llm_provider is not None:
                        logger.info("会话管理器：LLM 提供者已从配置创建")
                except Exception as e:
                    logger.warning("会话管理器：LLM 提供者创建失败，退化为纯 ASR 模式：%s", e)

        # 当前活跃会话 ID
        self._current_session_id: Optional[int] = None

        # 内存模式：无数据库时使用内存列表存储当前会话消息
        self._memory_messages: List[Message] = []
        self._memory_session: Optional[Session] = None
        self._memory_persona: Optional[Persona] = None

        logger.info(
            "会话管理器初始化完成：db=%s, llm=%s, max_context_tokens=%d, "
            "max_history_messages=%d, default_persona_id=%d",
            "可用" if self._repository else "不可用(内存模式)",
            "可用" if self._llm_provider else "不可用(纯ASR模式)",
            self._max_context_tokens,
            self._max_history_messages,
            self._default_persona_id,
        )

    # ─────────────────────────────────────────────────────────────
    # 核心入口
    # ─────────────────────────────────────────────────────────────

    def process_input(self, text: str, session_id: Optional[int] = None) -> str:
        """处理用户输入，返回 AI 回复

        核心入口，绝不抛异常。
        失败时返回友好的降级提示。

        流程：
        1. 确保有活跃会话
        2. 保存用户消息
        3. 组装上下文（system prompt + 历史 + 当前输入）
        4. 调用 LLM
        5. 保存 AI 回复
        6. 返回回复文本

        Args:
            text: 用户输入文本
            session_id: 可选的会话 ID，None 则使用当前活跃会话

        Returns:
            AI 回复文本；失败时返回降级提示
        """
        try:
            # 0. 基本校验
            if not text or not text.strip():
                return ""

            # 1. 确保有活跃会话
            active_session_id = self._get_or_create_session(session_id)
            if active_session_id is None:
                logger.error("无法获取或创建会话")
                return self._fallback_response(text)

            # 2. 保存用户消息
            user_message = Message(
                role="user",
                content=text.strip(),
                session_id=active_session_id,
                token_count=self._estimate_tokens(text.strip()),
            )
            self._save_message(user_message)

            # 3. 无 LLM 时直接返回降级提示
            if self._llm_provider is None:
                return self._fallback_response(text)

            # 4. 组装上下文
            context_messages = self.get_context_messages(active_session_id)

            # 5. 调用 LLM
            try:
                reply = self._llm_provider.chat(context_messages)
            except Exception as e:
                logger.error("调用 LLM 失败：%s", e)
                return self._fallback_response(text)

            if reply is None or not reply.strip():
                logger.warning("LLM 返回空回复")
                return self._fallback_response(text)

            # 6. 保存 AI 回复
            assistant_message = Message(
                role="assistant",
                content=reply.strip(),
                session_id=active_session_id,
                token_count=self._estimate_tokens(reply.strip()),
            )
            self._save_message(assistant_message)

            logger.info(
                "会话 %d 处理完成，用户输入 %d tokens，AI 回复 %d tokens",
                active_session_id,
                user_message.token_count,
                assistant_message.token_count,
            )
            return reply.strip()

        except Exception as e:
            logger.error("process_input 发生未预期异常：%s", e, exc_info=True)
            return self._fallback_response(text)

    # ─────────────────────────────────────────────────────────────
    # 会话管理
    # ─────────────────────────────────────────────────────────────

    def create_session(self, persona_id: Optional[int] = None) -> Optional[int]:
        """创建新会话

        Args:
            persona_id: 人设 ID，None 则使用默认人设

        Returns:
            新会话的 ID；失败返回 None
        """
        try:
            pid = persona_id if persona_id is not None else self._default_persona_id

            # 数据库模式
            if self._repository is not None:
                session = self._repository.create_session(pid)
                if session is not None and session.id is not None:
                    # 补充 persona 对象
                    if session.persona_id is not None:
                        session.persona = self._repository.get_persona(session.persona_id)
                    self._current_session_id = session.id
                    logger.info("数据库模式：创建会话 %d，人设 ID=%d", session.id, pid)
                    return session.id
                logger.error("数据库模式：创建会话失败")
                return None

            # 内存模式
            self._memory_session = Session(persona_id=pid)
            self._memory_messages = []
            # 尝试获取默认人设信息（如果数据库可用但未用于会话存储）
            if self._repository is not None and pid is not None:
                self._memory_persona = self._repository.get_persona(pid)
            else:
                self._memory_persona = Persona(
                    name="默认助手",
                    system_prompt="你是一个友好的 AI 助手。",
                    id=pid,
                )
            # 内存模式下使用负数 ID 以区分数据库 ID
            self._current_session_id = -1
            logger.info("内存模式：创建会话，人设 ID=%d", pid)
            return self._current_session_id

        except Exception as e:
            logger.error("创建会话异常：%s", e)
            return None

    def switch_persona(self, session_id: int, persona_id: int) -> bool:
        """切换会话人设

        Args:
            session_id: 会话 ID
            persona_id: 新的人设 ID

        Returns:
            True 表示切换成功，False 表示失败
        """
        try:
            # 验证人设是否存在
            persona: Optional[Persona] = None
            if self._repository is not None:
                persona = self._repository.get_persona(persona_id)
                if persona is None:
                    logger.warning("切换人设失败：人设 ID=%d 不存在", persona_id)
                    return False

                # 更新数据库
                if not self._repository.update_session(session_id, persona_id):
                    logger.error("切换人设失败：更新数据库失败，session_id=%d", session_id)
                    return False

                logger.info("数据库模式：会话 %d 切换人设为 %d（%s）", session_id, persona_id, persona.name)
                return True

            # 内存模式
            self._memory_persona = Persona(
                name=f"人设_{persona_id}",
                system_prompt="你是一个友好的 AI 助手。",
                id=persona_id,
            )
            if self._memory_session is not None:
                self._memory_session.persona_id = persona_id
                self._memory_session.persona = self._memory_persona
            logger.info("内存模式：会话切换人设为 %d", persona_id)
            return True

        except Exception as e:
            logger.error("切换人设异常：%s", e)
            return False

    # ─────────────────────────────────────────────────────────────
    # 上下文组装
    # ─────────────────────────────────────────────────────────────

    def get_context_messages(self, session_id: int) -> List[Dict[str, str]]:
        """获取上下文消息列表（智能截取）

        按 token 计数从最新消息往前截取，不超过 max_context_tokens。
        始终包含 system prompt。
        返回 OpenAI 格式的消息列表。

        Args:
            session_id: 会话 ID

        Returns:
            OpenAI 格式的消息字典列表
        """
        try:
            messages = self._load_messages(session_id)
            persona = self._load_persona(session_id)

            # 构建 system prompt
            system_prompt = "你是一个友好的 AI 助手。"
            if persona is not None and persona.system_prompt:
                system_prompt = persona.system_prompt

            system_token_count = self._estimate_tokens(system_prompt)
            result: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

            # 从最新消息往前累加 token，截取不超过限制
            remaining_tokens = self._max_context_tokens - system_token_count
            selected_messages: List[Message] = []

            for msg in reversed(messages):
                if msg.role == "system":
                    continue
                msg_tokens = msg.token_count if msg.token_count > 0 else self._estimate_tokens(msg.content)
                if remaining_tokens - msg_tokens < 0:
                    break
                remaining_tokens -= msg_tokens
                selected_messages.append(msg)

            # 反转回时间正序
            selected_messages.reverse()

            # 限制最大消息条数
            if len(selected_messages) > self._max_history_messages:
                selected_messages = selected_messages[-self._max_history_messages:]

            for msg in selected_messages:
                result.append(msg.to_dict())

            logger.debug(
                "上下文组装完成：system prompt %d tokens + %d 条历史消息，"
                "总计约 %d tokens",
                system_token_count,
                len(selected_messages),
                self._max_context_tokens - remaining_tokens,
            )
            return result

        except Exception as e:
            logger.error("组装上下文异常：%s", e)
            return [{"role": "system", "content": "你是一个友好的 AI 助手。"}]

    # ─────────────────────────────────────────────────────────────
    # 私有方法
    # ─────────────────────────────────────────────────────────────

    def _estimate_tokens(self, text: str) -> int:
        """估算文本 token 数

        启发式规则：中文字符数 / 1.5 + 英文单词数。

        Args:
            text: 待估算的文本

        Returns:
            估算的 token 数量
        """
        if not text:
            return 0

        # 统计中文字符数
        chinese_chars = len(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", text))
        # 移除中文字符后统计英文单词数
        text_without_chinese = re.sub(r"[\u4e00-\u9fff\u3400-\u4dbf]", " ", text)
        english_words = len(text_without_chinese.split())

        # 中文约 1.5 字符/token，英文约 1 单词/token
        token_count = int(chinese_chars / 1.5) + english_words
        return max(token_count, 1)

    def _get_or_create_session(self, session_id: Optional[int] = None) -> Optional[int]:
        """获取或创建会话

        Args:
            session_id: 指定的会话 ID；None 则使用当前活跃会话

        Returns:
            活跃会话 ID；失败返回 None
        """
        try:
            # 优先使用指定的 session_id
            if session_id is not None:
                if self._repository is not None:
                    session = self._repository.get_session(session_id)
                    if session is not None:
                        self._current_session_id = session_id
                        return session_id
                    logger.warning("指定的会话 ID=%d 不存在，将创建新会话", session_id)
                else:
                    # 内存模式下直接返回
                    self._current_session_id = session_id
                    return session_id

            # 使用当前活跃会话
            if self._current_session_id is not None:
                # 数据库模式下验证会话是否仍然存在
                if self._repository is not None:
                    session = self._repository.get_session(self._current_session_id)
                    if session is not None:
                        return self._current_session_id
                    logger.warning("当前会话 ID=%d 已失效，将创建新会话", self._current_session_id)
                else:
                    return self._current_session_id

            # 自动创建新会话
            return self.create_session()

        except Exception as e:
            logger.error("获取或创建会话异常：%s", e)
            return None

    def _save_message(self, message: Message) -> bool:
        """保存消息到存储

        Args:
            message: 待保存的消息对象

        Returns:
            True 表示保存成功，False 表示失败
        """
        try:
            if self._repository is not None and message.session_id is not None and message.session_id > 0:
                result = self._repository.save_message(message)
                if result is not None:
                    return True
                logger.warning("数据库保存消息失败，回退到内存存储")

            # 内存模式或数据库保存失败时
            self._memory_messages.append(message)
            return True

        except Exception as e:
            logger.error("保存消息异常：%s", e)
            # 最后兜底：尝试存入内存
            try:
                self._memory_messages.append(message)
            except Exception:
                pass
            return False

    def _load_messages(self, session_id: int) -> List[Message]:
        """加载会话消息

        优先从数据库加载，失败则使用内存中的消息。

        Args:
            session_id: 会话 ID

        Returns:
            消息列表
        """
        try:
            if self._repository is not None and session_id > 0:
                messages = self._repository.get_messages_by_session(session_id)
                if messages:
                    return messages
                # 数据库无数据时，可能是新会话，返回空列表
                return []

            # 内存模式
            return [
                msg for msg in self._memory_messages
                if msg.session_id == session_id or msg.session_id is None
            ]

        except Exception as e:
            logger.error("加载消息异常：%s", e)
            return self._memory_messages

    def _load_persona(self, session_id: int) -> Optional[Persona]:
        """加载会话关联的人设

        Args:
            session_id: 会话 ID

        Returns:
            Persona 对象；失败返回 None
        """
        try:
            if self._repository is not None and session_id > 0:
                session = self._repository.get_session(session_id)
                if session is not None and session.persona_id is not None:
                    return self._repository.get_persona(session.persona_id)

            # 内存模式
            return self._memory_persona

        except Exception as e:
            logger.error("加载人设异常：%s", e)
            return self._memory_persona

    def _fallback_response(self, text: str) -> str:
        """生成降级回复

        当 LLM 不可用或调用失败时，返回友好的降级提示。

        Args:
            text: 用户原始输入文本

        Returns:
            降级提示文本
        """
        return f"语音识别结果: {text}（AI 服务暂不可用）"
