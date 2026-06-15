"""MySQL 数据库连接池管理模块"""

import logging
from contextlib import contextmanager
from typing import Optional, Generator

try:
    import mysql.connector
    from mysql.connector import pooling, Error as MySQLError
    _MYSQL_AVAILABLE = True
except ImportError:
    _MYSQL_AVAILABLE = False
    MySQLError = Exception  # 占位，避免 NameError

logger = logging.getLogger(__name__)


class DatabasePool:
    """MySQL 连接池管理类
    
    负责管理 MySQL 数据库连接池，提供连接获取、关闭和可用性检查等功能。
    当数据库不可用时，所有方法均优雅降级，不向调用方抛出异常。
    """

    def __init__(self, config: dict) -> None:
        """初始化连接池
        
        Args:
            config: 数据库配置字典，需包含以下字段：
                - host: 数据库主机地址
                - port: 数据库端口
                - user: 数据库用户名
                - password: 数据库密码
                - database: 数据库名称
                - pool_size: 连接池大小（可选，默认5）
        """
        self._pool: Optional[pooling.MySQLConnectionPool] = None  # type: ignore
        self._config = config
        self._available = False

        if not _MYSQL_AVAILABLE:
            logger.warning("mysql-connector-python 未安装，数据库功能不可用")
            return

        self._init_pool(config)

    def _init_pool(self, config: dict) -> None:
        """创建连接池（内部方法）
        
        Args:
            config: 数据库配置字典
        """
        try:
            pool_size = int(config.get("pool_size", 5))
            self._pool = pooling.MySQLConnectionPool(
                pool_name="voice_assistant_pool",
                pool_size=pool_size,
                pool_reset_session=True,
                host=config.get("host", "localhost"),
                port=int(config.get("port", 3306)),
                user=config.get("user", "root"),
                password=config.get("password", ""),
                database=config.get("database", "voice_assistant"),
                charset="utf8mb4",
                use_unicode=True,
                connect_timeout=5,
            )
            self._available = True
            logger.info(
                "数据库连接池初始化成功，host=%s, database=%s, pool_size=%d",
                config.get("host"),
                config.get("database"),
                pool_size,
            )
        except MySQLError as e:
            logger.warning("数据库连接池初始化失败，将以无数据库模式运行：%s", e)
            self._pool = None
            self._available = False
        except Exception as e:
            logger.warning("数据库连接池初始化时发生未知错误：%s", e)
            self._pool = None
            self._available = False

    @contextmanager
    def get_connection(self) -> Generator:
        """获取数据库连接（上下文管理器）
        
        使用示例：
            with db_pool.get_connection() as conn:
                if conn is not None:
                    cursor = conn.cursor()
                    ...
        
        Yields:
            连接对象；若连接池不可用则 yield None
        """
        if not self._available or self._pool is None:
            yield None
            return

        conn = None
        try:
            conn = self._pool.get_connection()
            yield conn
        except MySQLError as e:
            logger.error("获取数据库连接失败：%s", e)
            self._available = False
            yield None
        except Exception as e:
            logger.error("获取数据库连接时发生未知错误：%s", e)
            yield None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def close(self) -> None:
        """关闭连接池，释放所有连接资源"""
        self._available = False
        self._pool = None
        logger.info("数据库连接池已关闭")

    def is_available(self) -> bool:
        """检查数据库连接池是否可用
        
        通过尝试获取一个连接来验证数据库是否可访问。
        
        Returns:
            True 表示数据库可用，False 表示不可用
        """
        if not _MYSQL_AVAILABLE or self._pool is None:
            return False

        try:
            with self.get_connection() as conn:
                if conn is None:
                    return False
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                cursor.fetchone()
                cursor.close()
                self._available = True
                return True
        except Exception as e:
            logger.warning("数据库可用性检查失败：%s", e)
            self._available = False
            return False
