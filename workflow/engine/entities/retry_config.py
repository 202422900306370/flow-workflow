from pydantic import BaseModel, Field

from workflow.consts.engine.error_handler import ErrorHandler

"""
重试机制配置
"""
class RetryConfig(BaseModel):
    """
    Configuration for node retry mechanism.

    :param timeout: Maximum timeout in seconds for node execution
    :param should_retry: Whether to enable retry mechanism
    :param max_retries: Maximum number of retry attempts
    :param error_strategy: Error handling strategy when retry fails
    :param custom_output: Custom output to return when retry fails
    """
    # 节点最大时间限制
    timeout: float = Field(default=60, alias="timeout")
    # 是否重试机制
    should_retry: bool = Field(default=False, alias="shouldRetry")
    # 最大重试次数
    max_retries: int = Field(default=0, alias="maxRetries")
    # 异常处理策略，默认中断流程
    error_strategy: int = Field(
        default=ErrorHandler.Interrupted.value, alias="errorStrategy"
    )
    # 重试失败的自定义输出，默认空字典
    custom_output: dict = Field(default_factory=dict, alias="customOutput")
