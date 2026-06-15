"""数据访问层 - 提供各业务实体的 CRUD 操作"""

import logging
from datetime import datetime
from typing import Optional, List

from .connection import DatabasePool
from conversation.models import Message, Session, Persona, PromptTemplate

logger = logging.getLogger(__name__)


class Repository:
    """数据访问层
    
    封装所有数据库 CRUD 操作，返回值使用 conversation/models.py 中定义的 dataclass。
    所有方法内部捕获异常，失败时返回 None 或空列表，保证调用方不会因数据库问题崩溃。
    所有 SQL 均使用参数化查询，防止 SQL 注入。
    """

    def __init__(self, db_pool: DatabasePool) -> None:
        """初始化数据访问层
        
        Args:
            db_pool: 数据库连接池实例
        """
        self._pool = db_pool

    # ─────────────────────────────────────────────────────────────
    # Sessions（会话）
    # ─────────────────────────────────────────────────────────────

    def create_session(self, persona_id: Optional[int] = None) -> Optional[Session]:
        """创建新会话
        
        Args:
            persona_id: 关联的人设 ID，可为 None
            
        Returns:
            创建成功的 Session 对象；失败返回 None
        """
        sql = "INSERT INTO sessions (persona_id) VALUES (%s)"
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return None
                cursor = conn.cursor(dictionary=True)
                cursor.execute(sql, (persona_id,))
                conn.commit()
                session_id = cursor.lastrowid
                cursor.close()
                return self.get_session(session_id)
        except Exception as e:
            logger.error("创建会话失败：%s", e)
            return None

    def get_session(self, session_id: int) -> Optional[Session]:
        """根据 ID 查询会话
        
        Args:
            session_id: 会话 ID
            
        Returns:
            Session 对象；不存在或失败返回 None
        """
        sql = "SELECT id, persona_id, created_at, updated_at FROM sessions WHERE id = %s"
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return None
                cursor = conn.cursor(dictionary=True)
                cursor.execute(sql, (session_id,))
                row = cursor.fetchone()
                cursor.close()
                if row is None:
                    return None
                return Session(
                    id=row["id"],
                    persona_id=row["persona_id"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
        except Exception as e:
            logger.error("查询会话失败，session_id=%s：%s", session_id, e)
            return None

    def update_session(self, session_id: int, persona_id: Optional[int]) -> bool:
        """更新会话的人设关联
        
        Args:
            session_id: 会话 ID
            persona_id: 新的人设 ID，可为 None
            
        Returns:
            True 表示更新成功，False 表示失败
        """
        sql = "UPDATE sessions SET persona_id = %s WHERE id = %s"
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return False
                cursor = conn.cursor()
                cursor.execute(sql, (persona_id, session_id))
                conn.commit()
                success = cursor.rowcount > 0
                cursor.close()
                return success
        except Exception as e:
            logger.error("更新会话失败，session_id=%s：%s", session_id, e)
            return False

    def delete_session(self, session_id: int) -> bool:
        """删除会话（级联删除关联消息）
        
        Args:
            session_id: 会话 ID
            
        Returns:
            True 表示删除成功，False 表示失败
        """
        sql = "DELETE FROM sessions WHERE id = %s"
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return False
                cursor = conn.cursor()
                cursor.execute(sql, (session_id,))
                conn.commit()
                success = cursor.rowcount > 0
                cursor.close()
                return success
        except Exception as e:
            logger.error("删除会话失败，session_id=%s：%s", session_id, e)
            return False

    # ─────────────────────────────────────────────────────────────
    # Messages（消息）
    # ─────────────────────────────────────────────────────────────

    def save_message(self, message: Message) -> Optional[Message]:
        """保存一条消息到数据库
        
        Args:
            message: 待保存的 Message 对象，需包含 session_id、role、content
            
        Returns:
            含数据库 ID 的 Message 对象；失败返回 None
        """
        sql = (
            "INSERT INTO messages (session_id, role, content, token_count) "
            "VALUES (%s, %s, %s, %s)"
        )
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return None
                cursor = conn.cursor(dictionary=True)
                cursor.execute(
                    sql,
                    (message.session_id, message.role, message.content, message.token_count),
                )
                conn.commit()
                msg_id = cursor.lastrowid
                cursor.close()
                # 返回带 ID 的新对象
                return Message(
                    id=msg_id,
                    session_id=message.session_id,
                    role=message.role,
                    content=message.content,
                    token_count=message.token_count,
                    created_at=message.created_at,
                )
        except Exception as e:
            logger.error("保存消息失败：%s", e)
            return None

    def get_messages_by_session(self, session_id: int) -> List[Message]:
        """获取指定会话的全部消息，按创建时间升序排列
        
        Args:
            session_id: 会话 ID
            
        Returns:
            Message 列表；失败或无数据返回空列表
        """
        sql = (
            "SELECT id, session_id, role, content, token_count, created_at "
            "FROM messages WHERE session_id = %s ORDER BY created_at ASC"
        )
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return []
                cursor = conn.cursor(dictionary=True)
                cursor.execute(sql, (session_id,))
                rows = cursor.fetchall()
                cursor.close()
                return [self._row_to_message(row) for row in rows]
        except Exception as e:
            logger.error("查询会话消息失败，session_id=%s：%s", session_id, e)
            return []

    def get_recent_messages(self, session_id: int, limit: int = 20) -> List[Message]:
        """获取指定会话最近的 N 条消息，按创建时间升序排列
        
        Args:
            session_id: 会话 ID
            limit: 最大返回数量，默认 20
            
        Returns:
            Message 列表；失败或无数据返回空列表
        """
        sql = (
            "SELECT id, session_id, role, content, token_count, created_at "
            "FROM messages WHERE session_id = %s "
            "ORDER BY created_at DESC LIMIT %s"
        )
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return []
                cursor = conn.cursor(dictionary=True)
                cursor.execute(sql, (session_id, limit))
                rows = cursor.fetchall()
                cursor.close()
                # DESC 查询后反转，保证返回结果仍为升序
                rows.reverse()
                return [self._row_to_message(row) for row in rows]
        except Exception as e:
            logger.error("查询最近消息失败，session_id=%s：%s", session_id, e)
            return []

    # ─────────────────────────────────────────────────────────────
    # Personas（人设）
    # ─────────────────────────────────────────────────────────────

    def create_persona(self, persona: Persona) -> Optional[Persona]:
        """创建新人设
        
        Args:
            persona: 待创建的 Persona 对象，需包含 name 和 system_prompt
            
        Returns:
            含数据库 ID 的 Persona 对象；失败返回 None
        """
        sql = (
            "INSERT INTO personas (name, system_prompt, description) "
            "VALUES (%s, %s, %s)"
        )
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return None
                cursor = conn.cursor(dictionary=True)
                cursor.execute(sql, (persona.name, persona.system_prompt, persona.description))
                conn.commit()
                persona_id = cursor.lastrowid
                cursor.close()
                return self.get_persona(persona_id)
        except Exception as e:
            logger.error("创建人设失败：%s", e)
            return None

    def get_persona(self, persona_id: int) -> Optional[Persona]:
        """根据 ID 查询人设
        
        Args:
            persona_id: 人设 ID
            
        Returns:
            Persona 对象；不存在或失败返回 None
        """
        sql = (
            "SELECT id, name, system_prompt, description, created_at "
            "FROM personas WHERE id = %s"
        )
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return None
                cursor = conn.cursor(dictionary=True)
                cursor.execute(sql, (persona_id,))
                row = cursor.fetchone()
                cursor.close()
                if row is None:
                    return None
                return self._row_to_persona(row)
        except Exception as e:
            logger.error("查询人设失败，persona_id=%s：%s", persona_id, e)
            return None

    def get_all_personas(self) -> List[Persona]:
        """获取所有人设，按 ID 升序排列
        
        Returns:
            Persona 列表；失败或无数据返回空列表
        """
        sql = (
            "SELECT id, name, system_prompt, description, created_at "
            "FROM personas ORDER BY id ASC"
        )
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return []
                cursor = conn.cursor(dictionary=True)
                cursor.execute(sql)
                rows = cursor.fetchall()
                cursor.close()
                return [self._row_to_persona(row) for row in rows]
        except Exception as e:
            logger.error("查询所有人设失败：%s", e)
            return []

    def update_persona(self, persona: Persona) -> bool:
        """更新人设信息
        
        Args:
            persona: 含 id 字段的 Persona 对象
            
        Returns:
            True 表示更新成功，False 表示失败
        """
        sql = (
            "UPDATE personas SET name = %s, system_prompt = %s, description = %s "
            "WHERE id = %s"
        )
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return False
                cursor = conn.cursor()
                cursor.execute(
                    sql,
                    (persona.name, persona.system_prompt, persona.description, persona.id),
                )
                conn.commit()
                success = cursor.rowcount > 0
                cursor.close()
                return success
        except Exception as e:
            logger.error("更新人设失败，persona_id=%s：%s", persona.id, e)
            return False

    # ─────────────────────────────────────────────────────────────
    # PromptTemplates（提示词模板）
    # ─────────────────────────────────────────────────────────────

    def create_template(self, template: PromptTemplate) -> Optional[PromptTemplate]:
        """创建提示词模板
        
        Args:
            template: 待创建的 PromptTemplate 对象，需包含 name 和 template 字段
            
        Returns:
            含数据库 ID 的 PromptTemplate 对象；失败返回 None
        """
        sql = (
            "INSERT INTO prompt_templates (name, template, variables, description) "
            "VALUES (%s, %s, %s, %s)"
        )
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return None
                cursor = conn.cursor(dictionary=True)
                cursor.execute(
                    sql,
                    (template.name, template.template, template.variables, template.description),
                )
                conn.commit()
                tpl_id = cursor.lastrowid
                cursor.close()
                return self.get_template(tpl_id)
        except Exception as e:
            logger.error("创建提示词模板失败：%s", e)
            return None

    def get_template(self, template_id: int) -> Optional[PromptTemplate]:
        """根据 ID 查询提示词模板
        
        Args:
            template_id: 模板 ID
            
        Returns:
            PromptTemplate 对象；不存在或失败返回 None
        """
        sql = (
            "SELECT id, name, template, variables, description, created_at "
            "FROM prompt_templates WHERE id = %s"
        )
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return None
                cursor = conn.cursor(dictionary=True)
                cursor.execute(sql, (template_id,))
                row = cursor.fetchone()
                cursor.close()
                if row is None:
                    return None
                return self._row_to_template(row)
        except Exception as e:
            logger.error("查询提示词模板失败，template_id=%s：%s", template_id, e)
            return None

    def get_all_templates(self) -> List[PromptTemplate]:
        """获取所有提示词模板，按名称升序排列
        
        Returns:
            PromptTemplate 列表；失败或无数据返回空列表
        """
        sql = (
            "SELECT id, name, template, variables, description, created_at "
            "FROM prompt_templates ORDER BY name ASC"
        )
        try:
            with self._pool.get_connection() as conn:
                if conn is None:
                    return []
                cursor = conn.cursor(dictionary=True)
                cursor.execute(sql)
                rows = cursor.fetchall()
                cursor.close()
                return [self._row_to_template(row) for row in rows]
        except Exception as e:
            logger.error("查询所有提示词模板失败：%s", e)
            return []

    # ─────────────────────────────────────────────────────────────
    # 私有辅助方法
    # ─────────────────────────────────────────────────────────────

    @staticmethod
    def _row_to_message(row: dict) -> Message:
        """将数据库行字典转换为 Message 对象"""
        return Message(
            id=row["id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            token_count=row.get("token_count", 0),
            created_at=row["created_at"] if isinstance(row["created_at"], datetime) else datetime.now(),
        )

    @staticmethod
    def _row_to_persona(row: dict) -> Persona:
        """将数据库行字典转换为 Persona 对象"""
        return Persona(
            id=row["id"],
            name=row["name"],
            system_prompt=row["system_prompt"],
            description=row.get("description", ""),
            created_at=row["created_at"] if isinstance(row["created_at"], datetime) else datetime.now(),
        )

    @staticmethod
    def _row_to_template(row: dict) -> PromptTemplate:
        """将数据库行字典转换为 PromptTemplate 对象"""
        return PromptTemplate(
            id=row["id"],
            name=row["name"],
            template=row["template"],
            variables=row.get("variables", ""),
            description=row.get("description", ""),
            created_at=row["created_at"] if isinstance(row["created_at"], datetime) else datetime.now(),
        )
