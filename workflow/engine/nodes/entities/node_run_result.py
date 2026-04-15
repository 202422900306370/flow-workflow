from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from workflow.engine.callbacks.openai_types_sse import GenerateUsage
from workflow.exception.e import CustomException


class WorkflowNodeExecutionStatus(Enum):
    """
    Enumeration of workflow node execution statuses.

    This enum defines the possible states a workflow node can be in
    during its execution lifecycle.
    """

    RUNNING = "running"  # Node is currently executing
    SUCCEEDED = "succeeded"  # Node completed successfully
    FAILED = "failed"  # Node execution failed
    CANCELLED = "cancelled"  # Node execution was cancelled


class NodeRunOutputType(Enum):
    """
    Enumeration of node output data types.

    This enum defines the supported data types for node outputs
    in the workflow system.
    """

    STR = "string"  # String output type
    INT = "integer"  # Integer output type
    FLOAT = "number"  # Floating-point number output type
    BOOL = "boolean"  # Boolean output type

"""
节点执行结果实体类，DTO
"""
class NodeRunResult(BaseModel):
    """
    Result of a workflow node execution.

    This class encapsulates all the information about the execution
    of a workflow node, including inputs, outputs, status, and metadata.

    :param status: Current execution status of the node
    :param inputs: Input parameters passed to the node
    :param process_data: Intermediate processing data
    :param outputs: Output data produced by the node
    :param error_outputs: Error-related output data
    :param edge_source_handle: Source handle ID for nodes with multiple branches
    :param error: Error message if execution failed
    :param error_code: Numeric error code
    :param raw_output: Raw output from LLM nodes
    :param node_answer_content: Main answer content from the node
    :param node_answer_reasoning_content: Reasoning content from the node
    :param node_id: Unique identifier of the node
    :param alias_name: Human-readable name of the node
    :param node_type: Type/category of the node
    :param token_cost: Token usage information for LLM nodes
    """
    # 节点执行状态码，running:正在执行，succeeded:执行成功，failed:执行失败，cancelled:被取消
    status: WorkflowNodeExecutionStatus = WorkflowNodeExecutionStatus.RUNNING
    # 节点输入参数
    inputs: Dict[str, Any] = Field(default_factory=dict)
    # 节点执行过程中产生的中间数据，供后续节点使用
    process_data: dict = Field(default_factory=dict)
    # 节点输出参数
    outputs: Dict[str, Any] = Field(default_factory=dict)
    # 节点执行失败时的错误相关输出参数
    error_outputs: Dict[str, Any] = Field(default_factory=dict)
    # 对于存在多个分支的节点，标识当前结果所属的分支来源，值为对应的handle_id
    edge_source_handle: Optional[str] = (
        None
    )
    # 节点执行失败时的错误信息
    error: Optional[CustomException] = None
    # 原始的LLM输出
    raw_output: str = ""
    # 解析提取后的LLM输出内容
    node_answer_content: str = ""
    # LLM输出数据的COT内容
    node_answer_reasoning_content: str = ""
    # 节点ID
    node_id: str
    # 节点别名
    alias_name: str
    # 节点类型
    node_type: str
    # Token使用量，针对LLM节点
    token_cost: GenerateUsage | None = None  # Token usage for LLM nodes

    class Config:
        arbitrary_types_allowed = True
