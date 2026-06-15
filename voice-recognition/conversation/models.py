"""会话数据模型定义"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List


@dataclass
class Message:
    """消息模型
    
    表示对话中的一条消息，支持 system、user、assistant 三种角色。
    可通过 to_dict() 方法转换为 OpenAI API 所需的消息格式。
    
    Attributes:
        role: 消息角色，取值为 "system"、"user" 或 "assistant"
        content: 消息内容
        id: 消息唯一标识，持久化后由数据库分配
        session_id: 所属会话的标识
        token_count: 该消息的 token 数量
        created_at: 消息创建时间
    """
    role: str  # "system", "user", "assistant"
    content: str
    id: Optional[int] = None
    session_id: Optional[int] = None
    token_count: int = 0
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict:
        """转换为 OpenAI 消息格式
        
        Returns:
            符合 OpenAI Chat API 格式的字典，包含 role 和 content 字段。
        """
        return {"role": self.role, "content": self.content}


@dataclass
class Persona:
    """人设模型
    
    定义 AI 助手的人设，包含系统提示词和描述信息。
    不同的 Persona 可以让 AI 展现不同的性格和专业领域。
    
    Attributes:
        name: 人设名称
        system_prompt: 系统提示词，用于设定 AI 的行为方式
        id: 人设唯一标识，持久化后由数据库分配
        description: 人设的简要描述
        created_at: 人设创建时间
    """
    name: str
    system_prompt: str
    id: Optional[int] = None
    description: str = ""
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class Session:
    """会话模型
    
    表示一次完整的对话会话，关联特定的人设和消息列表。
    用于管理对话上下文，跟踪会话生命周期。
    
    Attributes:
        id: 会话唯一标识，持久化后由数据库分配
        persona_id: 关联的人设标识
        persona: 关联的人设对象
        messages: 该会话下的所有消息列表
        created_at: 会话创建时间
        updated_at: 会话最后更新时间
    """
    id: Optional[int] = None
    persona_id: Optional[int] = None
    persona: Optional[Persona] = None
    messages: List[Message] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)


@dataclass
class PromptTemplate:
    """提示词模板模型
    
    支持变量占位符的提示词模板，可通过 render() 方法
    将占位符替换为实际值，生成最终的提示词文本。
    
    模板中使用 {变量名} 格式的占位符，例如：
        "请以{style}的风格，介绍{topic}"
    
    Attributes:
        name: 模板名称
        template: 模板文本，支持 {变量名} 格式的占位符
        id: 模板唯一标识，持久化后由数据库分配
        variables: JSON 格式的变量列表描述
        description: 模板的简要描述
        created_at: 模板创建时间
    """
    name: str
    template: str
    id: Optional[int] = None
    variables: str = ""  # JSON 格式的变量列表
    description: str = ""
    created_at: datetime = field(default_factory=datetime.now)

    def render(self, **kwargs: str) -> str:
        """渲染模板，替换变量
        
        将模板中的 {变量名} 占位符替换为传入的关键字参数值。
        未传入的变量不会被替换，保持原样。
        
        Args:
            **kwargs: 变量名到值的映射
            
        Returns:
            替换变量后的文本
        """
        result: str = self.template
        for key, value in kwargs.items():
            result = result.replace(f"{{{key}}}", str(value))
        return result
