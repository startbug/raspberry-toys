# 语音识别助手（Voice Recognition Assistant）

基于树莓派 5 + Vosk 离线 ASR + DeepSeek LLM 的本地语音助手系统，支持离线语音识别与在线 AI 对话，具备完善的降级保护机制。

---

## 功能特性

- **离线语音识别**：使用 Vosk 中文大模型，无需联网即可完成语音转文字
- **AI 对话**：识别结果传入 DeepSeek LLM，实现智能语音问答
- **多轮上下文**：ConversationManager 维护会话上下文，支持连续对话
- **人设切换**：支持多种 AI 人格预设，灵活应对不同使用场景
- **优雅降级**：
  - MySQL 不可用 → 自动切换为内存模式，会话数据保存在进程内
  - LLM 不可用 → 退化为纯 ASR 工具，仅打印识别文本
- **实时显示**：识别过程中实时展示部分识别结果，最终结果后显示 AI 回复
- **systemd 集成**：支持 SIGTERM 优雅退出，可作为系统服务长期运行
- **滚动日志**：RotatingFileHandler 自动管理日志文件大小与备份数量

---

## 硬件要求

| 组件 | 推荐配置 |
|------|---------|
| 主板 | 树莓派 5（8GB 内存推荐，用于加载 Vosk 大模型） |
| 麦克风阵列 | ReSpeaker 2-Mics Pi HAT 或 ReSpeaker 4-Mic Array |
| 存储 | 32GB+ MicroSD（Class 10 / A1 以上） |
| 操作系统 | Raspberry Pi OS Bookworm（64-bit） |
| 网络 | 用于 DeepSeek API 调用（离线 ASR 不需要网络） |

> 使用 ReSpeaker 2-Mics HAT 时，请先按官方文档安装驱动：
> https://wiki.seeedstudio.com/ReSpeaker_2_Mics_Pi_HAT/

---

## 软件依赖

| 依赖 | 版本 | 用途 |
|------|------|------|
| Python | 3.9+ | 运行环境 |
| vosk | ≥0.3.45 | 离线 ASR 引擎 |
| pyaudio | ≥0.2.13 | 音频采集 |
| openai | ≥1.0.0 | DeepSeek API 客户端（兼容 OpenAI 接口） |
| mysql-connector-python | ≥8.0.33 | MySQL 数据库驱动 |
| pyyaml | ≥6.0 | 配置文件解析 |
| MySQL / MariaDB | 8.0+ / 10.6+ | 会话持久化（可选） |

---

## 安装步骤

### 1. 获取代码

```bash
git clone <repository_url>
cd raspberry-toys/voice-recognition
```

### 2. 创建虚拟环境

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. 安装 Python 依赖

```bash
# 安装 PyAudio 需要先安装系统依赖
sudo apt-get update
sudo apt-get install -y portaudio19-dev python3-dev

pip install -r requirements.txt
```

### 4. 下载 Vosk 中文模型

前往 [https://alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) 下载中文模型。

推荐使用 `vosk-model-cn-0.22`（约 1.5GB，识别效果最佳）：

```bash
mkdir -p /home/pi/models
cd /home/pi/models

# 下载中文大模型（约 1.5GB）
wget https://alphacephei.com/vosk/models/vosk-model-cn-0.22.zip
unzip vosk-model-cn-0.22.zip
rm vosk-model-cn-0.22.zip

# 验证目录结构
ls vosk-model-cn-0.22/
# 应包含：am/ conf/ graph/ ivector/ README 等文件
```

> 也可以使用轻量版 `vosk-model-small-cn-0.22`（约 42MB），适合内存较少的设备，但识别精度较低。

### 5. 配置 MySQL（可选）

如果不需要持久化会话记录，可跳过此步骤，系统将以内存模式运行。

```bash
# 安装 MySQL（树莓派推荐使用 MariaDB）
sudo apt-get install -y mariadb-server

# 启动服务并设置开机自启
sudo systemctl enable mariadb
sudo systemctl start mariadb

# 初始化数据库（运行建表 SQL）
sudo mysql < db/schema.sql

# 创建专用用户（请替换 your_password）
sudo mysql -e "CREATE USER 'voice_assistant'@'localhost' IDENTIFIED BY 'your_password';"
sudo mysql -e "GRANT ALL PRIVILEGES ON voice_assistant.* TO 'voice_assistant'@'localhost';"
sudo mysql -e "FLUSH PRIVILEGES;"
```

### 6. 配置文件

```bash
# 复制示例配置
cp config.yaml.example config.yaml

# 编辑配置（至少填写 DeepSeek API Key）
nano config.yaml
```

关键配置项说明见下方「配置说明」章节。

---

## 配置说明

`config.yaml` 各配置节说明：

```yaml
# ─── 数据库配置 ───────────────────────────────────────────────
database:
  host: "localhost"          # MySQL 主机地址
  port: 3306                 # MySQL 端口
  user: "voice_assistant"    # 数据库用户名
  password: "your_password"  # 数据库密码（请勿提交到版本控制）
  database: "voice_assistant" # 数据库名称
  pool_size: 3               # 连接池大小，树莓派资源有限建议 2~3

# ─── LLM 配置 ─────────────────────────────────────────────────
llm:
  provider: "deepseek"       # 当前支持：deepseek
  deepseek:
    api_key: "sk-xxx"        # DeepSeek API Key（必填）
    base_url: "https://api.deepseek.com"  # API 地址
    model: "deepseek-chat"   # 模型名称
    temperature: 0.7         # 回复随机性（0.0~1.0，越高越随机）
    max_tokens: 2048         # 单次回复最大 token 数
    timeout: 30              # 请求超时秒数

# ─── ASR 配置 ─────────────────────────────────────────────────
asr:
  model_path: "/home/pi/models/vosk-model-cn-0.22"  # Vosk 模型路径
  sample_rate: 16000         # 采样率（与模型匹配，通常 16000）
  device_index: null         # 音频设备索引（null 使用系统默认）

# ─── 会话配置 ─────────────────────────────────────────────────
conversation:
  max_context_tokens: 4096   # 发送给 LLM 的最大上下文 token 数
  max_history_messages: 50   # 保留的最大历史消息条数
  default_persona_id: 1      # 默认人设 ID（对应 personas 表）

# ─── 日志配置 ─────────────────────────────────────────────────
logging:
  level: "INFO"              # 日志级别：DEBUG / INFO / WARNING / ERROR
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  file: "/var/log/voice-assistant/voice-asr.log"  # 日志文件路径
  max_bytes: 10485760        # 单文件最大字节数（10MB）
  backup_count: 5            # 保留的备份文件数量
```

---

## 使用方法

### 直接运行

```bash
# 激活虚拟环境
source .venv/bin/activate

# 以默认配置运行
python realtime_asr.py

# 指定配置文件
python realtime_asr.py --config /etc/voice-assistant/config.yaml

# 查看可用音频设备列表
python realtime_asr.py --list-devices

# 指定音频设备（使用设备索引）
python realtime_asr.py --device 2

# 覆盖模型路径
python realtime_asr.py --model /path/to/vosk-model-cn-0.22
```

运行后，对着麦克风说话，识别结果和 AI 回复将实时显示：

```
[识别中] 今天天气怎么...
[用户] 今天天气怎么样
[助手] 您好！我目前没有接入实时天气数据，但您可以告诉我您所在的城市，我来为您提供建议。
```

按 `Ctrl+C` 退出，程序将优雅关闭所有资源。

### systemd 服务部署

1. **创建日志目录**：

```bash
sudo mkdir -p /var/log/voice-assistant
sudo chown pi:pi /var/log/voice-assistant
```

2. **编辑服务文件**（根据实际路径修改）：

```bash
sudo nano /etc/systemd/system/voice-asr.service
```

参考 `voice-asr.service` 文件内容：

```ini
[Unit]
Description=Voice Recognition Assistant
After=network.target sound.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/raspberry-toys/voice-recognition
ExecStart=/home/pi/raspberry-toys/voice-recognition/.venv/bin/python realtime_asr.py
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
```

3. **启用并启动服务**：

```bash
sudo systemctl daemon-reload
sudo systemctl enable voice-asr
sudo systemctl start voice-asr

# 查看实时日志
sudo journalctl -u voice-asr -f
```

4. **管理服务**：

```bash
sudo systemctl status voice-asr   # 查看状态
sudo systemctl restart voice-asr  # 重启
sudo systemctl stop voice-asr     # 停止
```

---

## 架构说明

```
用户语音输入
     │
     ▼
[PyAudio]  ← 16kHz / 单声道 / 16-bit PCM
音频采集
     │ 音频帧（8000 采样点 / 0.5秒）
     ▼
[Vosk ASR]
离线语音识别
     │ 最终识别文本
     ▼
[ConversationManager]  ← config.yaml
 会话管理 & 上下文组装
     ├── [Repository]  ← MySQL
     │   会话 / 消息持久化
     │   （不可用时退化为内存模式）
     │
     └── [LLMProviderFactory]
         LLM 调用
              │
              ▼
         [DeepSeekProvider]  ← DeepSeek API
         AI 回复生成
              │
              ▼
         打印输出到终端
```

**模块职责简述**：

| 模块 | 职责 |
|------|------|
| `realtime_asr.py` | 主入口：组合所有模块，驱动主循环 |
| `conversation/` | 会话管理：上下文组装、多会话隔离、人设切换 |
| `llm/` | LLM 抽象层：屏蔽不同提供者的接口差异 |
| `db/` | 数据库层：连接池管理、CRUD 操作封装 |

---

## 开发说明

### 目录结构

```
voice-recognition/
├── realtime_asr.py          # 主入口脚本
├── config.yaml              # 运行配置（不提交到 git）
├── config.yaml.example      # 配置示例模板
├── requirements.txt         # Python 依赖清单
├── voice-asr.service        # systemd 服务配置
├── .gitignore               # git 忽略规则
│
├── conversation/            # 会话管理模块
│   ├── __init__.py          # 导出：Message, Session, Persona, ConversationManager 等
│   ├── models.py            # 数据模型：Message, Persona, Session, PromptTemplate
│   └── manager.py           # ConversationManager：核心调度，管理上下文与 LLM 调用
│
├── db/                      # 数据库模块
│   ├── __init__.py          # 导出：DatabasePool, Repository
│   ├── connection.py        # DatabasePool：MySQL 连接池，支持优雅降级
│   ├── repository.py        # Repository：封装所有数据库 CRUD 操作
│   └── schema.sql           # 建表 SQL：personas, sessions, messages, prompt_templates
│
└── llm/                     # LLM 集成模块
    ├── __init__.py          # 导出：BaseLLMProvider, DeepSeekProvider, LLMProviderFactory
    ├── base_provider.py     # 抽象基类：定义 LLM 提供者接口
    ├── deepseek_provider.py # DeepSeek 实现：兼容 OpenAI SDK
    └── provider_factory.py  # 工厂类：根据配置创建提供者实例
```

### 扩展 LLM 提供者

如需接入其他 LLM（如通义千问、智谱 GLM），参考以下步骤：

1. 在 `llm/` 下新建 `qwen_provider.py`，继承 `BaseLLMProvider`
2. 实现 `chat(messages)` 方法
3. 在 `provider_factory.py` 的 `_PROVIDER_REGISTRY` 中注册
4. 在 `config.yaml` 中设置 `llm.provider: "qwen"` 及对应配置节

---

## 许可证

MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
