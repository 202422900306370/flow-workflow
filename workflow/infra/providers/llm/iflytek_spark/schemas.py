"""
Data schemas and models for iFlytek Spark LLM provider.

This module defines the data structures used for communication with the Spark API,
including message formats, function definitions, and response models.
"""

from typing import Any, Dict

from pydantic import BaseModel

"""
SparkAI消息实体类
"""
class SparkAiMessage(BaseModel):
    """
    Message structure for Spark AI conversations.

    :param role: The role of the message sender (e.g., 'user', 'assistant')
    :param content: The actual message content
    :param content_type: Type of content, defaults to 'text'
    """
    # 消息角色
    role: str
    # 消息内容
    content: str
    # 消息类型，默认text
    content_type: str = "text"

"""
外部工具实体类
"""
class Function:
    """
    Function definition for Spark function calling.

    This class represents a function that can be called by the Spark LLM,
    including its parameters, name, and description.
    """

    def __init__(
        self,
        parameters: object,
        name: str = "extractor_parameter",
        description: str = "Extract corresponding parameters based on user's question",
    ):
        """
        Initialize a function definition.

        :param parameters: Function parameters schema
        :param name: Function name, defaults to 'extractor_parameter'
        :param description: Function description, defaults to parameter extraction description
        """
        # 工具名称
        self.name = name
        # 功能描述
        self.description = description
        # 工具输入参数
        self.parameters = parameters

    def dict(self) -> Dict[str, Any]:
        """
        Convert function definition to dictionary format.

        :return: Dictionary representation of the function
        """
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }

"""
定义LLM实时流失输出时的消息结构
"""
class StreamOutputMsg(BaseModel):
    """
    Stream output message structure for real-time responses.

    :param domain: The domain or model being used
    :param llm_response: The LLM response data
    :param exception_occurred: Flag indicating if an exception occurred during processing
    """
    # 具体模型版本名称
    domain: str
    # LLM的响应数据，包含生成的文本、函数调用信息等
    llm_response: dict
    # 状态标志位，指示在处理/生成当前流式信息时是否发生了异常
    exception_occurred: bool = False
