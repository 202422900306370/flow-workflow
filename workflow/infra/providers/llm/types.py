from typing import Dict, List, Optional

from pydantic import BaseModel

"""
LLM输入消息实体类
"""
class SystemUserMsg(BaseModel):
    """
    Data model for system and user message components in LLM conversations.

    This class encapsulates the different types of messages that can be sent
    to a Large Language Model, including system instructions, user messages,
    and processed conversation history.
    """
    # 系统消息
    system_msg: Optional[Dict] = (
        None  # System-level instructions or context for the LLM
    )
    # 用户输入消息
    user_msg: Optional[Dict] = None  # User input message content
    # 历史消息
    processed_history: List = []  # List of previously processed conversation messages
