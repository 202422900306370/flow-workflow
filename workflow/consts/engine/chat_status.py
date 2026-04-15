"""
Chat status constants.

This module defines the execution-state constants used to track
a chat interaction’s life-cycle inside the workflow engine.
"""

from enum import Enum

"""
会话状态机
"""
class ChatStatus(Enum):
    """
    Chat status enumeration.

    Tracks the execution state of chat operations.
    """
    # 准备阶段，心跳检测
    PING = "ping"
    # 正在运行
    RUNNING = "running"
    # 被打断
    INTERRUPT = "interrupt"
    # 正常结束
    FINISH_REASON = "stop"

"""
Spark LLM执行状态机
"""
class SparkLLMStatus(Enum):
    """
    XFLLM (Xinghuo Large Language Model) execution status enumeration.

    Tracks the execution state of LLM operations.
    """
    # 开始
    START = 0
    # 运行中
    RUNNING = 1
    # 执行结束
    END = 2
