-- 语音助手数据库表结构
-- 字符集：utf8mb4，支持完整 Unicode（含 emoji）

CREATE DATABASE IF NOT EXISTS voice_assistant DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE voice_assistant;

-- ─────────────────────────────────────────────────────────────
-- 人设表
-- 存储 AI 助手的不同人格设定，每条记录代表一种角色配置
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS personas (
    id          INT AUTO_INCREMENT PRIMARY KEY COMMENT '人设唯一标识',
    name        VARCHAR(100) NOT NULL           COMMENT '人设名称',
    system_prompt TEXT NOT NULL                 COMMENT '系统提示词，用于设定 AI 行为方式',
    description VARCHAR(500) DEFAULT ''         COMMENT '人设简要描述',
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_name (name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='人设配置表';

-- ─────────────────────────────────────────────────────────────
-- 会话表
-- 每条记录代表一次完整的对话会话，关联特定人设
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS sessions (
    id          INT AUTO_INCREMENT PRIMARY KEY COMMENT '会话唯一标识',
    persona_id  INT                            COMMENT '关联人设 ID，人设删除后置 NULL',
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP              COMMENT '会话创建时间',
    updated_at  DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '会话最后更新时间',
    FOREIGN KEY (persona_id) REFERENCES personas(id) ON DELETE SET NULL,
    INDEX idx_persona (persona_id),
    INDEX idx_updated (updated_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='对话会话表';

-- ─────────────────────────────────────────────────────────────
-- 消息表
-- 存储会话中的每一条消息，支持 system / user / assistant 三种角色
-- 会话删除时级联删除关联消息
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS messages (
    id          INT AUTO_INCREMENT PRIMARY KEY  COMMENT '消息唯一标识',
    session_id  INT NOT NULL                    COMMENT '所属会话 ID',
    role        ENUM('system', 'user', 'assistant') NOT NULL COMMENT '消息角色',
    content     TEXT NOT NULL                   COMMENT '消息内容',
    token_count INT DEFAULT 0                   COMMENT '消息 token 数量',
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '消息创建时间',
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
    INDEX idx_session (session_id),
    INDEX idx_session_created (session_id, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='对话消息表';

-- ─────────────────────────────────────────────────────────────
-- 提示词模板表
-- 存储可复用的提示词模板，支持 {变量名} 格式的占位符
-- ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS prompt_templates (
    id          INT AUTO_INCREMENT PRIMARY KEY  COMMENT '模板唯一标识',
    name        VARCHAR(100) NOT NULL UNIQUE    COMMENT '模板名称（唯一）',
    template    TEXT NOT NULL                   COMMENT '模板内容，使用 {变量名} 作为占位符',
    variables   VARCHAR(500) DEFAULT ''         COMMENT '变量列表描述（JSON 格式）',
    description VARCHAR(500) DEFAULT ''         COMMENT '模板简要描述',
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    INDEX idx_name (name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='提示词模板表';

-- ─────────────────────────────────────────────────────────────
-- 初始数据
-- 插入默认人设，供系统首次启动时使用
-- ─────────────────────────────────────────────────────────────
INSERT INTO personas (name, system_prompt, description) VALUES
('默认助手', '你是一个友好的语音助手，请用简洁的中文回答用户的问题。', '默认的语音助手人设');
