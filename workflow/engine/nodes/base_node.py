import asyncio
import base64
import json
import os
from abc import abstractmethod
from asyncio import Event
from typing import Any, AsyncIterator, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field, PrivateAttr

from workflow.consts.engine.chat_status import ChatStatus, SparkLLMStatus
from workflow.consts.engine.model_provider import ModelProviderEnum
from workflow.consts.engine.template import TemplateSplitType, TemplateType
from workflow.consts.engine.timeout import QueueTimeout
from workflow.domain.entities.chat import HistoryItem
from workflow.engine.callbacks.callback_handler import ChatCallBacks
from workflow.engine.callbacks.openai_types_sse import GenerateUsage
from workflow.engine.entities.history import (
    EnableChatHistoryV2,
    History,
    ProcessArrayMethod,
)
from workflow.engine.entities.msg_or_end_dep_info import MsgOrEndDepInfo
from workflow.engine.entities.node_entities import NodeType
from workflow.engine.entities.node_running_status import NodeRunningStatus
from workflow.engine.entities.output_mode import EndNodeOutputModeEnum
from workflow.engine.entities.private_config import PrivateConfig
from workflow.engine.entities.retry_config import RetryConfig
from workflow.engine.entities.variable_pool import ParamKey, VariablePool
from workflow.engine.nodes.entities.node_run_result import (
    NodeRunResult,
    WorkflowNodeExecutionStatus,
)
from workflow.engine.nodes.util.frame_processor import (
    AIPaaSFrameProcessor,
    FrameProcessor,
    FrameProcessorFactory,
    UnionFrame,
)
from workflow.engine.nodes.util.prompt import (
    PromptUtils,
    TemplateUnitObj,
    process_prompt,
)
from workflow.exception.e import CustomException
from workflow.exception.errors.code_convert import CodeConvert
from workflow.exception.errors.err_code import CodeEnum
from workflow.extensions.otlp.log_trace.node_log import NodeLog
from workflow.extensions.otlp.trace.span import Span
from workflow.infra.providers.llm.chat_ai import ChatAI
from workflow.infra.providers.llm.chat_ai_factory import ChatAIFactory
from workflow.infra.providers.llm.iflytek_spark.const import RespFormatEnum
from workflow.infra.providers.llm.iflytek_spark.schemas import (
    SparkAiMessage,
    StreamOutputMsg,
)
from workflow.infra.providers.llm.types import SystemUserMsg


class BaseNode(BaseModel):
    """
    Base class for all workflow nodes.

    This class defines the common structure and behavior for all nodes in the workflow engine.
    It provides the foundation for node execution, configuration, and result handling.

    :param input_identifier: List of input identifiers for this node
    :param output_identifier: List of output identifiers for this node
    :param node_type: Type of the node (e.g., 'llm', 'decision', 'code')
    :param alias_name: Human-readable name for the node
    :param node_id: Unique identifier for the node
    :param retry_config: Configuration for retry mechanism
    :param stream_node_first_token: Event to track if streaming node has sent first token
    :param remarkVisible: Whether the remark is visible in UI
    :param remark: Additional remarks or notes for the node
    """
    # 输入标识符列表
    input_identifier: List[Any]
    # 输出标识符列表
    output_identifier: List[Any]
    # 节点类型
    node_type: str = ""
    # 别名
    alias_name: str = ""
    # 节点ID
    node_id: str = ""
    #
    _private_config: PrivateConfig = PrivateAttr(default_factory=PrivateConfig)
    # 重试配置
    retry_config: RetryConfig = Field(default_factory=RetryConfig)
    # 首token事件对象
    stream_node_first_token: Event = Field(
        default_factory=Event
    )
    # 备注是否可见
    remarkVisible: bool = False
    remark: str = ""

    class Config:
        arbitrary_types_allowed = True

    """
    节点执行方法 (抽象方法)，由具体子类实现
    """
    @abstractmethod
    async def async_execute(
        self,
        variable_pool: VariablePool,
        span: Span,
        event_log_node_trace: NodeLog | None = None,
        **kwargs: Any,
    ) -> NodeRunResult:
        """
        Execute the node asynchronously.

        This method should be implemented by all subclasses to define
        the asynchronous execution logic for the specific node type.

        :param variable_pool: Pool containing variables and their values
        :param span: Tracing span for monitoring and debugging
        :param event_log_node_trace: Optional node trace logging
        :param kwargs: Additional keyword arguments including:
            - callback: Hook method for callbacks
        :return: NodeRunResult containing execution results
        """
        raise NotImplementedError

    """
    产生的增量内容实时推送到流式队列中，供消息节点和end节点使用
    """
    async def put_stream_content(
        self,
        node_id: str,
        variable_pool: VariablePool,
        msg_or_end_node_deps: Dict[str, MsgOrEndDepInfo],
        domain: str,
        content: dict,
    ) -> None:
        """
        Put request content into the streaming queue.

        This method handles the streaming output by putting content into the
        appropriate streaming queues for dependent nodes.

        :param node_id: ID of the current node
        :param variable_pool: Pool containing variables and streaming data
        :param msg_or_end_node_deps: Dependencies on message or end nodes
        :param domain: Domain/model name for the content
        :param content: Content to be streamed
        :return: None
        """
        # 流式节点第一次发送内容时，标记流式节点已发送首token
        try:
            # 更新变量池的流式节点首token状态
            if not variable_pool.get_stream_node_has_sent_first_token(node_id):
                variable_pool.set_stream_node_has_sent_first_token(node_id)
            # 更新当前节点的流式输出状态
            if not self.stream_node_first_token.is_set():
                self.stream_node_first_token.set()
            # 当前节点的输出流式内容如果没有msg/End流式节点数据依赖，则返回
            """
            用于判断是否有节点数据依赖当前的流式输出内容（逻辑层面）
            """
            if not msg_or_end_node_deps:
                return
            # 当前节点的输出没有 msg/end流式节点依赖，直接返回
            """
            用于判断变量池中是否有当前节点的流失输出数据存储 （物理层面）
            """
            if not variable_pool.stream_data:
                return
            # 将LLM输出存储到变量池中，供有数据依赖的消息节点和end节点使用
            for msg_end_node, info in msg_or_end_node_deps.items():
                data_dep = info.data_dep
                if node_id in data_dep:
                    await variable_pool.stream_data[msg_end_node][node_id].put(
                        StreamOutputMsg(domain=domain, llm_response=content)
                    )
        except Exception as e:
            raise e

    """
    流结束信号，生成一个标记”输出已结束“的特殊对象
    """
    def get_stream_done_content(self) -> dict:
        """
        Get the content indicating streaming is complete.

        This method returns a dictionary that signals the end of streaming
        for this node.

        :return: Dictionary with finish_reason set to "stop"
        """
        return {"finish_reason": ChatStatus.FINISH_REASON.value}

    """
    构建成功结果，标准化“执行成功”后的返回对象NodeRunResult
    """
    def success(
        self,
        inputs: dict,
        outputs: dict,
        raw_output: Optional[str] = "",
        token_cost: Optional[GenerateUsage] = None,
    ) -> NodeRunResult:
        """
        Create a successful node execution result.

        This method creates a NodeRunResult object indicating successful
        execution of the node with the provided parameters.

        :param inputs: Input parameters for the node
        :param outputs: Output parameters from the node
        :param raw_output: Raw execution result
        :param token_cost: Token usage information for LLM nodes
        :return: NodeRunResult with SUCCEEDED status
        """
        result = NodeRunResult(
            status=WorkflowNodeExecutionStatus.SUCCEEDED,
            inputs=inputs,
            outputs=outputs,
            raw_output=raw_output if raw_output else "",
            node_id=self.node_id,
            alias_name=self.alias_name,
            node_type=self.node_type,
        )
        if token_cost:
            result.token_cost = token_cost
        return result

    """
    构建失败结果，标准化“执行失败”后的返回对象及错误追踪NodeRunResult
    """
    def fail(self, error: Exception, code_enum: CodeEnum, span: Span) -> NodeRunResult:
        """
        Create a failed node execution result.

        This method creates a NodeRunResult object indicating failed
        execution of the node with the provided error information.

        :param error: The exception that caused the failure
        :param code_enum: Error code enumeration
        :param span: Tracing span for recording the exception
        :return: NodeRunResult with FAILED status
        """
        # 记录错误信息到当前span中，便于后续在链路中追踪和定位问题
        span.record_exception(error)
        # 对于已知异常，直接使用原异常信息；对于未知异常，封装成CustomException后返回
        if isinstance(error, CustomException):
            return NodeRunResult(
                status=WorkflowNodeExecutionStatus.FAILED,
                error=error,
                node_id=self.node_id,
                alias_name=self.alias_name,
                node_type=self.node_type,
            )
        else:
            return NodeRunResult(
                status=WorkflowNodeExecutionStatus.FAILED,
                error=CustomException(
                    code_enum,
                    cause_error=error,
                ),
                node_id=self.node_id,
                alias_name=self.alias_name,
                node_type=self.node_type,
            )


# List of node types that support branching logic
BRANCH_NODE_TYPE = [
    NodeType.IF_ELSE.value,
    NodeType.DECISION_MAKING.value,
    NodeType.QUESTION_ANSWER.value,
]


class OutputNodeFrameData(BaseModel):
    """
    Data structure for streaming output frames from output nodes.

    This class represents a single frame of streaming output data,
    containing both content and metadata about the frame.

    :param content: Main content from the model
    :param reasoning_content: Reasoning/thinking content from the model
    :param data_type: Type of data (e.g., "text", "json")
    :param is_end: Whether this is the final frame in the stream
    :param exception_occurred: Whether an exception occurred during processing
    """

    # Model content
    content: str = ""
    # Model reasoning content
    reasoning_content: str = ""
    # Data type
    data_type: str = "text"
    # Whether this is the end frame
    is_end: bool = False
    # Whether an exception occurred
    exception_occurred: bool = False


class BaseOutputNode(BaseNode):
    """
    Base class for nodes that handle streaming output data.

    This class extends BaseNode to provide specialized functionality
    for nodes that process and output streaming data, such as message
    nodes and end nodes.

    :param streamOutput: Whether this node supports streaming output
    """

    streamOutput: bool = Field(default=False)

    @abstractmethod
    async def async_execute(
        self,
        variable_pool: VariablePool,
        span: Span,
        event_log_node_trace: NodeLog | None = None,
        **kwargs: Any,
    ) -> NodeRunResult:
        """
        Execute the output node asynchronously.

        This method should be implemented by all subclasses to define
        the asynchronous execution logic for the specific output node type.

        :param variable_pool: Pool containing variables and their values
        :param span: Tracing span for monitoring and debugging
        :param event_log_node_trace: Optional node trace logging
        :param kwargs: Additional keyword arguments
        :return: NodeRunResult containing execution results
        """
        raise NotImplementedError

    async def await_pre_output_node_complete(
        self,
        msg_or_end_node_deps: Dict[str, MsgOrEndDepInfo],
        node_run_status: Dict[str, NodeRunningStatus],
    ) -> bool:
        """
        Wait for preceding message nodes to complete execution.

        This method waits for all dependent message nodes to finish
        their execution before proceeding with the current node.

        :param msg_or_end_node_deps: Dependencies on message or end nodes
        :param node_run_status: Status tracking for all nodes
        :return: True if node should run, False if it should be skipped
        """
        is_run = True
        # Wait for preceding message nodes to complete execution
        for dep_msg_node in msg_or_end_node_deps[self.node_id].node_dep:
            await node_run_status[dep_msg_node].complete.wait()
            if node_run_status[self.node_id].not_run.is_set():
                # This node is logically running but actually not running
                is_run = False
                break
        return is_run

    def add_output_into_not_stream_output_cache(
        self,
        output_node_frame_data_: OutputNodeFrameData,
        not_stream_output_cache: dict[str, list[Any]],
    ) -> None:
        """
        Add output frame data to non-streaming output cache.

        This method accumulates output content and reasoning content
        into the cache for non-streaming output scenarios.

        :param output_node_frame_data_: Frame data to be cached
        :param not_stream_output_cache: Cache for non-streaming output
        :return: None
        """
        if output_node_frame_data_.content:
            not_stream_output_cache["content"].append(output_node_frame_data_.content)
        if output_node_frame_data_.reasoning_content:
            not_stream_output_cache["reasoning_content"].append(
                output_node_frame_data_.reasoning_content
            )

    async def deal_output_stream_msg(
        self,
        variable_pool: VariablePool,
        template: str,
        reasoning_template: str,
        callbacks: ChatCallBacks,
        node_run_status: Dict[str, NodeRunningStatus],
        span: Span,
    ) -> Optional[OutputNodeFrameData]:
        """
        Process streaming output for output nodes.

        This method handles the streaming output processing for output nodes,
        managing both normal content and reasoning content streams.

        :param variable_pool: Pool containing variables and streaming data
        :param template: Template for normal content processing
        :param reasoning_template: Template for reasoning content processing
        :param callbacks: Callback handlers for streaming events
        :param node_run_status: Status tracking for all nodes
        :param span: Tracing span for monitoring
        :return: The final frame of the stream, or None if not applicable
        """

        # Cache content output of LLM nodes
        llm_output_cache: Dict[str, List[OutputNodeFrameData]] = {}

        # Cache reasoning/thinking output of LLM nodes
        llm_reasoning_content: Dict[str, List[OutputNodeFrameData]] = {}

        # Track whether each LLM node has finished output
        llm_output_status: Dict[str, bool] = {}

        # Track whether an exception occurred for each LLM node;
        # if True, values should be fetched directly from the variable pool
        llm_occur_exception: Dict[str, bool] = {}

        class TemplateUnit(BaseModel):
            template: str
            template_type: TemplateType
            unit_list: list[TemplateUnitObj]

            class Config:
                arbitrary_types_allowed = True

        # Build template units for reasoning and normal content
        template_units: list[TemplateUnit] = [
            TemplateUnit(
                template=reasoning_template,
                template_type=TemplateType.REASONING,
                unit_list=[],
            ),
            TemplateUnit(
                template=template, template_type=TemplateType.NORMAL, unit_list=[]
            ),
        ]
        for template_unit in template_units:
            template_unit.unit_list = PromptUtils.get_template_unit(
                self.node_id, template_unit.template, variable_pool, span
            )

        # Initialize output caches for all referenced dependency nodes
        for template_unit in template_units:
            for unit in template_unit.unit_list:
                if unit.ref_node_info:
                    llm_output_cache[unit.ref_node_info.ref_node_id] = []
                    llm_reasoning_content[unit.ref_node_info.ref_node_id] = []

        # Cache buffers for non-streaming output frames
        not_stream_output_cache: dict[str, list] = {
            "reasoning_content": [],
            "content": [],
        }

        # Stream outputs for different template types (reasoning and normal)
        for template_unit in template_units:
            async for output_node_frame_data in self.msg_or_end_node_stream_output(
                variable_pool=variable_pool,
                template_unit_list=template_unit.unit_list,
                node_run_status=node_run_status,
                llm_output_cache=llm_output_cache,
                llm_reasoning_content=llm_reasoning_content,
                template_type=template_unit.template_type,
                llm_output_status=llm_output_status,
                llm_occur_exception=llm_occur_exception,
                span=span,
            ):
                if (
                    output_node_frame_data.is_end
                    and template_unit.template_type == TemplateType.NORMAL
                ):
                    # Only in NORMAL mode with is_end=True should this be treated as the final frame
                    if not self.streamOutput:
                        self.add_output_into_not_stream_output_cache(
                            output_node_frame_data, not_stream_output_cache
                        )
                        return OutputNodeFrameData(
                            content="".join(not_stream_output_cache["content"]),
                            reasoning_content="".join(
                                not_stream_output_cache["reasoning_content"]
                            ),
                            data_type="text",
                            is_end=True,
                        )
                    return output_node_frame_data
                else:
                    if not self.streamOutput:
                        self.add_output_into_not_stream_output_cache(
                            output_node_frame_data, not_stream_output_cache
                        )
                        continue
                    await callbacks.on_node_process(
                        code=0,
                        node_id=self.node_id,
                        alias_name=self.alias_name,
                        message=output_node_frame_data.content,
                        reasoning_content=output_node_frame_data.reasoning_content,
                    )
        return None

    def get_variable_from_vp(
        self,
        variable_pool: VariablePool,
        template_unit: TemplateUnitObj,
        span: Span,
        template_type: TemplateType = TemplateType.NORMAL,
    ) -> OutputNodeFrameData:
        """
        Retrieve variable value from variable pool and format as output frame data.

        This method processes a template unit by retrieving its value from the
        variable pool and formatting it according to the template type.

        :param variable_pool: Pool containing variables and their values
        :param template_unit: Template unit containing variable information
        :param span: Tracing span for monitoring
        :param template_type: Type of template (NORMAL or REASONING)
        :return: OutputNodeFrameData containing the processed variable value
        """
        val = process_prompt(
            node_id=self.node_id,
            key_name=template_unit.key,
            variable_pool=variable_pool,
            span=span,
        )
        val = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        return OutputNodeFrameData(
            content=val if template_type == TemplateType.NORMAL else "",
            reasoning_content=val if template_type == TemplateType.REASONING else "",
            data_type="text",
            is_end=template_unit.is_end,
        )

    def _is_valid_stream_dependency(
        self,
        dep_node_id: str,
        template_unit: TemplateUnitObj,
        variable_pool: VariablePool,
    ) -> bool:
        """
        Check if a dependency node supports streaming output.

        This method determines whether a dependent node can provide streaming
        output based on its node type and configuration.

        :param dep_node_id: ID of the dependent node
        :param template_unit: Template unit containing variable information
        :param variable_pool: Pool containing system parameters and node configurations
        :return: True if the dependency supports streaming, False otherwise
        """
        node_type = dep_node_id.split(":")[0]

        if node_type in [NodeType.LLM.value, NodeType.AGENT.value]:
            # LLM and Agent nodes always support streaming
            return True

        if not template_unit.ref_node_info:
            raise ValueError(f"Node {dep_node_id} has no ref node info")

        if node_type == NodeType.KNOWLEDGE_PRO.value:
            # Knowledge Pro nodes support streaming except for result variables
            return not template_unit.ref_node_info.ref_var_name.startswith("result")

        if node_type == NodeType.FLOW.value:
            # Flow nodes support streaming only in prompt mode
            flow_output_mode = variable_pool.system_params.get(
                ParamKey.FlowOutputMode, node_id=dep_node_id
            )
            return flow_output_mode == EndNodeOutputModeEnum.PROMPT_MODE.value

        return False

    async def _process_llm_output_stream(
        self,
        dep_node_id: str,
        variable_pool: VariablePool,
        template_unit: TemplateUnitObj,
        span: Span,
        llm_output_cache: Dict[str, List[OutputNodeFrameData]] = {},
        llm_reasoning_content: Dict[str, List[OutputNodeFrameData]] = {},
        template_type: TemplateType = TemplateType.NORMAL,
        llm_output_status: Dict[str, bool] = {},
        llm_occur_exception: Dict[str, bool] = {},
    ) -> AsyncIterator[OutputNodeFrameData]:
        """
        Process streaming output from LLM or related nodes.

        This method handles the streaming output processing for LLM, Agent,
        Knowledge Pro, and Flow nodes, managing frame processing and exception handling.

        :param dep_node_id: ID of the dependent node providing the stream
        :param variable_pool: Pool containing variables and node protocols
        :param template_unit: Template unit containing variable information
        :param span: Tracing span for monitoring
        :param llm_output_cache: Cache for LLM output content
        :param llm_reasoning_content: Cache for LLM reasoning content
        :param template_type: Type of template (NORMAL or REASONING)
        :param llm_output_status: Status tracking for LLM nodes
        :param llm_occur_exception: Exception tracking for LLM nodes
        :return: AsyncIterator yielding OutputNodeFrameData
        """
        frame_processor = None
        dep_node_id_prefix = dep_node_id.split(":")[0]

        if dep_node_id_prefix in [
            NodeType.AGENT.value,
            NodeType.KNOWLEDGE_PRO.value,
            NodeType.FLOW.value,
        ]:
            # Get frame processor for specialized node types
            frame_processor = FrameProcessorFactory.get_processor(dep_node_id_prefix)
        else:
            # LLM Node - get processor based on model source
            dep_node_protocol = variable_pool.get_node_protocol(dep_node_id)
            model_source = dep_node_protocol.nodeParam.get(
                "source", ModelProviderEnum.XINGHUO.value
            )
            frame_processor = FrameProcessorFactory.get_processor(model_source)

        async for data in self._deal_llm_output_stream_msg(
            template_unit=template_unit,
            dep_node_id=dep_node_id,
            variable_pool=variable_pool,
            llm_output_cache=llm_output_cache,
            llm_reasoning_content=llm_reasoning_content,
            template_type=template_type,
            llm_output_status=llm_output_status,
            frame_processor=frame_processor,
            span=span,
        ):
            if data.exception_occurred:
                # LLM encountered an interruption exception, get all values from variable pool
                llm_occur_exception[dep_node_id] = True
                data = self.get_variable_from_vp(
                    variable_pool=variable_pool,
                    template_unit=template_unit,
                    template_type=template_type,
                    span=span,
                )
            if data.is_end and not template_unit.is_end:
                data.is_end = template_unit.is_end
            yield data

    async def msg_or_end_node_stream_output(
        self,
        variable_pool: VariablePool,
        template_unit_list: list[TemplateUnitObj],
        node_run_status: Dict[str, NodeRunningStatus],
        span: Span,
        llm_output_cache: Dict[str, List[OutputNodeFrameData]] = {},
        llm_reasoning_content: Dict[str, List[OutputNodeFrameData]] = {},
        template_type: TemplateType = TemplateType.NORMAL,
        llm_output_status: Dict[str, bool] = {},
        llm_occur_exception: Dict[str, bool] = {},
    ) -> AsyncIterator[OutputNodeFrameData]:
        """
        Handle streaming output for different referenced node types.

        This method processes template units and generates streaming output
        based on the type of referenced nodes (constants, variables, LLM outputs).

        :param variable_pool: Pool containing variables and streaming data
        :param template_unit_list: List of template units to process
        :param node_run_status: Status tracking for all nodes
        :param span: Tracing span for monitoring
        :param llm_output_cache: Cache for LLM output content
        :param llm_reasoning_content: Cache for LLM reasoning content
        :param template_type: Type of template (NORMAL or REASONING)
        :param llm_output_status: Status tracking for LLM nodes
        :param llm_occur_exception: Exception tracking for LLM nodes
        :return: AsyncIterator yielding OutputNodeFrameData
        """

        for template_unit in template_unit_list:
            # Handle constant data
            if template_unit.key_type == TemplateSplitType.CONSTS.value:
                yield OutputNodeFrameData(
                    content=(
                        template_unit.value
                        if template_type == TemplateType.NORMAL
                        else ""
                    ),
                    reasoning_content=(
                        template_unit.value
                        if template_type == TemplateType.REASONING
                        else ""
                    ),
                    data_type="text",
                    is_end=template_unit.is_end,
                )

            dep_node_id = (
                template_unit.ref_node_info.ref_node_id
                if template_unit.ref_node_info
                else ""
            )

            # Handle node data
            if template_unit.key_type == TemplateSplitType.VARIABLE.value:
                if not self._is_valid_stream_dependency(
                    dep_node_id, template_unit, variable_pool
                ):
                    # If not an LLM node, get value from variable pool
                    await node_run_status[dep_node_id].complete.wait()
                    res: OutputNodeFrameData = self.get_variable_from_vp(
                        variable_pool=variable_pool,
                        template_unit=template_unit,
                        template_type=template_type,
                        span=span,
                    )
                    yield res
                    continue

                await node_run_status[dep_node_id].processing.wait()
                if node_run_status[dep_node_id].not_run.is_set():
                    # Node is logically running but actually not running
                    yield OutputNodeFrameData(is_end=template_unit.is_end)
                    continue

                llm_output_status.setdefault(dep_node_id, False)

                if dep_node_id in llm_occur_exception:
                    # Dependent streaming output node has encountered an exception, get value directly from variable pool
                    data: OutputNodeFrameData = self.get_variable_from_vp(
                        variable_pool=variable_pool,
                        template_unit=template_unit,
                        template_type=template_type,
                        span=span,
                    )
                    if data.is_end and not template_unit.is_end:
                        data.is_end = template_unit.is_end
                    yield data
                    continue

                async for data in self._process_llm_output_stream(
                    template_unit=template_unit,
                    dep_node_id=dep_node_id,
                    variable_pool=variable_pool,
                    llm_output_cache=llm_output_cache,
                    llm_reasoning_content=llm_reasoning_content,
                    template_type=template_type,
                    llm_output_status=llm_output_status,
                    llm_occur_exception=llm_occur_exception,
                    span=span,
                ):
                    yield data

            if template_unit.key_type == TemplateSplitType.LLM_JSON.value:
                # If LLM node output is in JSON format, get parsed JSON value from variable pool
                await node_run_status[dep_node_id].complete.wait()
                val = process_prompt(
                    node_id=self.node_id,
                    key_name=template_unit.key,
                    variable_pool=variable_pool,
                    span=span,
                )
                val = (
                    val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
                )
                yield OutputNodeFrameData(
                    content=val if template_type == TemplateType.NORMAL else "",
                    reasoning_content=(
                        val if template_type == TemplateType.REASONING else ""
                    ),
                    data_type="text",
                    is_end=template_unit.is_end,
                )

    async def _llm_stream_output(
        self,
        dep_node_id: str,
        output_cache: Dict[str, List[OutputNodeFrameData]],
        template_type: TemplateType,
        is_reasoning: bool,
    ) -> AsyncIterator[OutputNodeFrameData]:
        """
        Stream output from cached LLM data.

        This method processes cached LLM output data and yields it as
        streaming output frames based on the template type and reasoning mode.

        :param dep_node_id: ID of the dependent node
        :param output_cache: Cache containing LLM output data
        :param template_type: Type of template (NORMAL or REASONING)
        :param is_reasoning: Whether this is reasoning content
        :return: AsyncIterator yielding OutputNodeFrameData
        """
        for _, data in enumerate(output_cache[dep_node_id]):
            if template_type == TemplateType.REASONING:
                yield OutputNodeFrameData(
                    reasoning_content=(
                        data.reasoning_content if is_reasoning else data.content
                    ),
                    data_type="text",
                    is_end=data.is_end,
                )
            else:
                yield OutputNodeFrameData(
                    content=(data.reasoning_content if is_reasoning else data.content),
                    data_type="text",
                    is_end=data.is_end,
                )

    async def _yield_output(
        self,
        dep_node_id: str,
        status: int,
        content: str,
        reasoning_content: str,
        llm_output_cache: Dict[str, List[OutputNodeFrameData]] = {},
        llm_reasoning_content: Dict[str, List[OutputNodeFrameData]] = {},
        template_type: TemplateType = TemplateType.NORMAL,
        is_reasoning: bool = False,
    ) -> AsyncIterator[OutputNodeFrameData]:
        """
        Yield output data and manage caching for LLM responses.

        This method processes LLM output content and reasoning content,
        managing caching and yielding appropriate output frames.

        :param dep_node_id: ID of the dependent node
        :param status: Status code from LLM response
        :param content: Main content from LLM
        :param reasoning_content: Reasoning content from LLM
        :param llm_output_cache: Cache for LLM output content
        :param llm_reasoning_content: Cache for LLM reasoning content
        :param template_type: Type of template (NORMAL or REASONING)
        :param is_reasoning: Whether this is reasoning content
        :return: AsyncIterator yielding OutputNodeFrameData
        """
        # If outputting reasoning chain variables
        if reasoning_content:
            llm_reasoning_content[dep_node_id].append(
                OutputNodeFrameData(reasoning_content=reasoning_content)
            )
        else:
            # Reasoning chain output completed, return directly
            llm_reasoning_content[dep_node_id].append(OutputNodeFrameData(is_end=True))
            llm_output_cache[dep_node_id].append(
                OutputNodeFrameData(
                    content=content, is_end=(status == SparkLLMStatus.END.value)
                )
            )
            if is_reasoning:
                # If outputting reasoning process, can exit after output
                return
        if is_reasoning:
            # Currently outputting reasoning content
            yield OutputNodeFrameData(
                reasoning_content=(
                    reasoning_content if template_type == TemplateType.REASONING else ""
                ),
                content=(
                    reasoning_content if template_type == TemplateType.NORMAL else ""
                ),
                data_type="text",
            )
        else:
            # Currently outputting LLM output content
            if content:
                yield OutputNodeFrameData(
                    reasoning_content=(
                        content if template_type == TemplateType.REASONING else ""
                    ),
                    content=(content if template_type == TemplateType.NORMAL else ""),
                    data_type="text",
                    is_end=(status == SparkLLMStatus.END.value),
                )

    async def _process_queue_output(
        self,
        dep_node_id: str,
        variable_pool: VariablePool,
        span: Span,
        llm_output_cache: Dict[str, List[OutputNodeFrameData]] = {},
        llm_reasoning_content: Dict[str, List[OutputNodeFrameData]] = {},
        template_type: TemplateType = TemplateType.NORMAL,
        llm_output_status: Dict[str, bool] = {},
        frame_processor: FrameProcessor = AIPaaSFrameProcessor(),
        is_reasoning: bool = False,
    ) -> AsyncIterator[OutputNodeFrameData]:
        """
        Process streaming output from the message queue.

        This method continuously processes messages from the streaming queue,
        handling frame processing, error handling, and output generation.

        :param dep_node_id: ID of the dependent node
        :param variable_pool: Pool containing streaming data queues
        :param span: Tracing span for monitoring
        :param llm_output_cache: Cache for LLM output content
        :param llm_reasoning_content: Cache for LLM reasoning content
        :param template_type: Type of template (NORMAL or REASONING)
        :param llm_output_status: Status tracking for LLM nodes
        :param frame_processor: Processor for handling frame data
        :param is_reasoning: Whether this is reasoning content
        :return: AsyncIterator yielding OutputNodeFrameData
        """
        queue = variable_pool.stream_data[self.node_id][dep_node_id]
        while True:
            try:
                # If the LLM node has already finished output, break directly
                # Scenario: User limited output token count, reasoning ended early, avoid waiting for content
                if llm_output_status[dep_node_id]:
                    break
                msg: StreamOutputMsg = await asyncio.wait_for(
                    queue.get(), timeout=QueueTimeout.AsyncQT.value
                )
                llm_response = msg.llm_response
                exception_occurred = msg.exception_occurred
                span.add_info_events(
                    {"recv": json.dumps(llm_response, ensure_ascii=False)}
                )
                frame: UnionFrame = frame_processor.process_frame(llm_response)
                code = frame.code
                status = int(frame.status)
                text = frame.text

                llm_output_status[dep_node_id] = (
                    True
                    if status == SparkLLMStatus.END.value
                    else llm_output_status[dep_node_id]
                )

                content = text.get("content", "")
                reasoning_content = text.get("reasoning_content", "")

                if code != 0:
                    # TODO: Handle error reporting
                    llm_output_status[dep_node_id] = True
                    if exception_occurred:
                        # When exception_occurred=True, an exception interruption occurred,
                        # engine adds an end frame with code=-1, return to upper layer
                        # so upper layer knows to get values from variable pool
                        yield OutputNodeFrameData(
                            reasoning_content="",
                            content="",
                            data_type="text",
                            is_end=True,
                            exception_occurred=True,
                        )
                    break
                async for data in self._yield_output(
                    dep_node_id,
                    status,
                    content,
                    reasoning_content,
                    llm_output_cache,
                    llm_reasoning_content,
                    template_type,
                    is_reasoning,
                ):
                    yield data
                if status == SparkLLMStatus.END.value or (
                    template_type == TemplateType.REASONING
                    and reasoning_content == ""
                    and is_reasoning
                ):
                    break
            except asyncio.TimeoutError:
                # TODO: Handle timeout exception
                break

    async def _deal_llm_output_stream_msg(
        self,
        template_unit: TemplateUnitObj,
        dep_node_id: str,
        variable_pool: VariablePool,
        span: Span,
        llm_output_cache: Dict[str, List[OutputNodeFrameData]] = {},
        llm_reasoning_content: Dict[str, List[OutputNodeFrameData]] = {},
        template_type: TemplateType = TemplateType.NORMAL,
        llm_output_status: Dict[str, bool] = {},
        frame_processor: FrameProcessor = AIPaaSFrameProcessor(),
    ) -> AsyncIterator[OutputNodeFrameData]:
        """
        Handle streaming output from LLM nodes.

        This method manages the streaming output processing for LLM nodes,
        including cache management and queue processing.

        :param template_unit: Template unit containing variable information
        :param dep_node_id: ID of the dependent LLM node
        :param variable_pool: Pool containing variables and streaming data
        :param span: Tracing span for monitoring
        :param llm_output_cache: Cache for LLM output content
        :param llm_reasoning_content: Cache for LLM reasoning content
        :param template_type: Type of template (NORMAL or REASONING)
        :param llm_output_status: Status tracking for LLM nodes
        :param frame_processor: Processor for handling frame data
        :return: AsyncIterator yielding OutputNodeFrameData
        """

        dep_var_name = variable_pool.get_variable_ref_node_id(
            self.node_id, template_unit.key, span=span
        ).ref_var_name
        is_reasoning = dep_var_name == "REASONING_CONTENT"

        if not is_reasoning:
            # If it's an LLM node, get values from message queue or from llm_output_cache
            if dep_node_id in llm_output_cache and llm_output_cache[dep_node_id]:
                async for data in self._llm_stream_output(
                    dep_node_id, llm_output_cache, template_type, is_reasoning
                ):
                    yield data
                # Ensure the last frame from model is obtained, otherwise get from queue later
                if llm_output_cache[dep_node_id][-1].is_end:
                    return
        else:
            if (
                dep_node_id in llm_reasoning_content
                and llm_reasoning_content[dep_node_id]
            ):
                async for data in self._llm_stream_output(
                    dep_node_id, llm_reasoning_content, template_type, is_reasoning
                ):
                    yield data
                # Ensure the last frame from model is obtained, otherwise get from queue later
                if llm_reasoning_content[dep_node_id][-1].is_end:
                    return
        async for data in self._process_queue_output(
            dep_node_id,
            variable_pool,
            span,
            llm_output_cache,
            llm_reasoning_content,
            template_type,
            llm_output_status,
            frame_processor,
            is_reasoning,
        ):
            yield data


class BaseLLMNode(BaseNode):
    """
    Base class for Large Language Model (LLM) nodes.

    This class provides the foundation for all LLM-based nodes in the workflow,
    including configuration, chat AI initialization, and message processing.

    :param url: API endpoint URL
    :param domain: Model domain/version
    :param temperature: Sampling temperature for generation
    :param appId: Application ID for authentication
    :param apiKey: API key for authentication
    :param apiSecret: API secret for authentication
    :param maxTokens: Maximum number of tokens to generate
    :param uid: User identifier
    :param template: Prompt template
    :param systemTemplate: System prompt template
    :param topK: Top-K sampling parameter
    :param patch_id: List of patch IDs
    :param respFormat: Response format (0=text, 1=json)
    :param enableChatHistory: Whether to enable chat history
    :param enableChatHistoryV2: Chat history v2 configuration
    :param re_match_pattern: Regex pattern for matching responses
    :param source: Model provider source
    :param searchDisable: Whether to disable search functionality
    :param extraParams: Additional parameters
    :param chat_ai: Chat AI instance
    """
    # 模型版本标识
    domain: str = Field(...)
    # 鉴权三元组(ID,Key,Secret)
    appId: str = Field(...)
    apiKey: str = Field(default="")
    apiSecret: str = Field(default="")
    # 模型的API访问地址
    url: str = Field(default="")
    # 生成本文的采样参数
    temperature: float = Field(gt=0, le=1, default=1.0)
    # 生成文本的最大token数
    maxTokens: int = Field(gt=0, default=2048)
    # 用户唯一标识符
    uid: str = Field(default="")
    # 用户提示词模板<human prompt template>
    template: str = Field(default="")
    # 系统提示词模板<System prompt template>
    systemTemplate: str = Field(default="")
    # 大模型生辰下一个字时，从概率最高的前k个字中随机选择一个，k值越小，生成结果越确定；k值越大，生成结果越随机
    topK: int = Field(default=3)
    # 微调的补丁ID
    patch_id: list = Field(default_factory=list)
    # 0-文本格式，1-纯json格式，2-前端可渲染的其他自定义格式
    respFormat: Literal[0, 1, 2] = 0
    # 核心历史管理配置
    enableChatHistory: bool = Field(default=False)
    enableChatHistoryV2: EnableChatHistoryV2 = Field(
        default_factory=EnableChatHistoryV2
    )
    # 结果提取正则模式
    re_match_pattern: str = Field(default=r"```(json)?(.*)```")
    # 模型供应商来源
    source: str = Field(default=ModelProviderEnum.XINGHUO.value)
    # 是否禁用检索功能，默认为True，开启后可在对话中使用检索插件进行知识检索
    searchDisable: bool = Field(default=True)
    # 传给底层SDK的额外参数
    extraParams: dict = Field(default_factory=dict)

    """
    统一适配，调用ChatAIFactory创建ChatAI实例，底层SDK根据source和domain等参数自动适配不同模型和版本
    """
    def _get_chat_ai(self) -> ChatAI:
        """
        Get or create the ChatAI instance for this LLM node.

        This method initializes the ChatAI instance using the ChatAIFactory
        with the node's configuration parameters.

        :return: ChatAI instance configured for this node
        """

        return ChatAIFactory.get_chat_ai(
            model_source=(
                ModelProviderEnum.XINGHUO.value
                if not hasattr(self, "source")
                else self.source
            ),
            model_url=self.url,
            model_name=self.domain,
            spark_version="",
            temperature=self.temperature if hasattr(self, "temperature") else None,
            app_id=self.appId,
            api_key=self.apiKey,
            api_secret=self.apiSecret,
            max_tokens=self.maxTokens if hasattr(self, "maxTokens") else None,
            top_k=self.topK if hasattr(self, "topK") else None,
            patch_id=self.patch_id,
            uid=self.uid,
            stream_node_first_token=self.stream_node_first_token,
        )
    """
    精细化Token剪裁，尽可能多地保留最近的对话轮数
    输出：SystemUserMsg: Object(system_msg:[dict], user_msg:dict, processed_history:list[dict])
    """
    def _process_history(
        self,
        user_input: str,
        span_context: Span,
        history: list[SparkAiMessage] | None = [],
        history_v2: History | None = None,
        system_input: str = "",
    ) -> SystemUserMsg:
        """
        Process chat history and prepare system/user messages.

        This method processes the chat history, system input, and user input
        to prepare the messages for LLM interaction.

        :param user_input: User's input message
        :param span_context: Tracing span for logging
        :param history: Legacy chat history format
        :param history_v2: New chat history format with token management
        :param system_input: System prompt input
        :return: SystemUserMsg containing processed messages
        """
        system_msg = None
        processed_history: list[dict[str, Any]] | list[HistoryItem] = []
        # 针对原始history格式，将消息对象转换为Python字典
        if history:
            processed_history = [h.dict() for h in history]
            span_context.add_info_events(
                {"history": json.dumps(processed_history, ensure_ascii=False)}
            )
        # 如果定义了系统指令，将其包装成{"role": "system", "content": system_input}的格式
        if system_input:
            system_msg = {"role": "system", "content": system_input}
            span_context.add_info_events(
                {"system_input": json.dumps(system_msg, ensure_ascii=False)}
            )
        # 封装当前用户输入成{"role": "user", "content": user_input}的格式 (提问)
        user_msg = {"role": "user", "content": user_input}
        span_context.add_info_events({"user_input": str(user_msg)})

        if history_v2:
            """
            预留给历史消息的token数 = 模型最大token数 - 当前系统消息token数 - 当前用户输入token数
            """
            system_input_usage = 0
            # 计算当前系统消息token数量
            if system_msg:
                system_input_usage = ProcessArrayMethod.calculate_message_token(
                    system_msg
                )
            # 计算当前用户输入token数量
            user_inpt_usage = ProcessArrayMethod.calculate_message_token(user_msg)
            max_token = history_v2.max_token - system_input_usage - user_inpt_usage
            rounds = history_v2.rounds
            # 对历史消息进行预处理，按照时间顺序从旧到新进行token剪裁，尽可能保留更多的对话轮数
            processed_history = history_v2.process_history(
                data=history_v2.origin_history, max_token=max_token, rounds=rounds
            )
        return SystemUserMsg(
            system_msg=system_msg, # 当前对话的系统消息
            user_msg=user_msg, # 当前对话的用户消息
            processed_history=processed_history, # 预处理后的历史消息列表
        )
    """
    多模态消息组装
    1、图片进行Base64编码; 2、传入信息按照[图片信息，系统消息，历史记录，用户当前输入]顺序拼接；3、针对OpenAI等不同供应商，对消息结构进行微调
    """
    def _assemble_messages(
        self,
        span_context: Span,
        system_user_msg: SystemUserMsg,
        history_v2: History | None = None,
        image_url: str = "",
    ) -> list:
        """
        Assemble the messages data for the request.

        This method combines system messages, chat history, user messages,
        and image content into a properly formatted message list.

        :param span_context: Tracing span for logging
        :param system_user_msg: System and user message data
        :param history_v2: Chat history with token management
        :param image_url: URL of image to include in the message
        :return: List of formatted messages for LLM request
        """
        user_message: list = []
        # 获取LLM输入参数的历史记录
        processed_history = system_user_msg.processed_history
        # 获取用户输入消息
        user_msg = system_user_msg.user_msg
        # 获取系统消息
        system_msg = system_user_msg.system_msg
        image_msg = None
        # 历史消息列表
        payload_comp_history: list[HistoryItem] = []
        # 如果进行最近历史消息的token裁剪
        if history_v2:
            payload_comp_history = processed_history.copy()
            # 如果包含图像信息
            if payload_comp_history and payload_comp_history[0].content_type == "image":
                if self.source == ModelProviderEnum.OPENAI.value:
                    payload_comp_history.pop(0)
                if self.source == ModelProviderEnum.XINGHUO.value:
                    # 从环境变量获取支持图片image\imagev3的模型范围
                    image_models = os.getenv(
                        "SPARK_IMAGE_MODEL_DOMAIN", "image,imagev3"
                    ).split(",")
                    # 判断当前模型是否支持图片
                    if self.domain in image_models:
                        # 如果image_url为空，则使用历史消息中的image消息内容
                        if not image_url:
                            image_url = payload_comp_history[0].content
                        payload_comp_history.pop(0)
        # 如果图像是url类型传输，则加载图像并进行Base64编码
        if image_url:
            import requests  # type: ignore

            image_response = requests.get(image_url)
            if image_response.status_code != 200:
                raise Exception(f"Failed to download image from {image_url}")
            image_msg = {
                "role": "user",
                "content": str(
                    base64.b64encode(image_response.content).decode("utf-8")
                ),
                "content_type": "image",
            }
            span_context.add_info_events({"image": str(image_url)})
        # Don't upload base64
        if image_msg:
            span_context.add_info_events(
                {"user_message": json.dumps(user_message[1:], ensure_ascii=False)}
            )
        else:
            span_context.add_info_events(
                {"user_message": json.dumps(user_message, ensure_ascii=False)}
            )
        # payload_comp_history的 对象列表 转为 dict列表
        history = [
            item if isinstance(item, dict) else item.__dict__
            for item in payload_comp_history
        ]
        # user_message的组成顺序为:[图像信息，系统信息，历史信息（不包含图像），用户输入信息]
        user_message.extend(filter(None, [image_msg, system_msg, *history, user_msg]))
        return user_message

    """
    调度入口，处理与LLM的完整交互流程，包括消息准备、API调用、响应处理和流式输出等
    输出: token使用情况、响应内容、思考推理内容、历史记录
    """
    async def _chat_with_llm(
        self,
        flow_id: str,
        variable_pool: VariablePool,
        span: Span,
        msg_or_end_node_deps: Dict[str, MsgOrEndDepInfo] | None = None,
        history_chat: list[SparkAiMessage] | None = None,
        history_v2: History | None = None,
        prompt_template: str = "",
        system_prompt_template: str = "",
        image_url: str = "",
        stream: bool = False,
        event_log_node_trace: NodeLog | None = None,
    ) -> Tuple[dict, str, str, list]:
        """
        Chat with the LLM and process the response.

        This method handles the complete LLM interaction flow, including
        message preparation, API calls, response processing, and streaming.

        :param flow_id: Unique identifier for the workflow flow
        :param variable_pool: Pool containing variables and streaming data
        :param span: Tracing span for monitoring
        :param msg_or_end_node_deps: Dependencies on message or end nodes
        :param history_chat: Legacy chat history
        :param history_v2: New chat history with token management
        :param prompt_template: Template for user prompt
        :param system_prompt_template: Template for system prompt
        :param image_url: URL of image to include
        :param stream: Whether to enable streaming mode
        :param event_log_node_trace: Node trace logging
        :return: Tuple containing (token_usage, response_text, reasoning_content, processed_history)
        """
        # 获取AI实例
        chat_ai = self._get_chat_ai()
        # 保留最近Token数量的历史记录，先按round数裁剪，再按token数裁剪
        """
        system_user_msg: 
        {
            system_msg:{"role":"system","content": system_input }, 
            user_msg:{"role":"user","content": user_input }, 
            processed_history:[history_chat]
        }
        """
        system_user_msg = self._process_history(
            user_input=prompt_template,
            history=history_chat,
            history_v2=history_v2,
            system_input=system_prompt_template,
            span_context=span,
        )
        # 提取LLM信息，为[ {”image“: 图像信息}，{"system": 系统信息}，{"history": 历史信息（不包含图像）}，{"user": 用户输入信息} ]的格式进行组装
        user_message = self._assemble_messages(
            system_user_msg=system_user_msg,
            history_v2=history_v2,
            image_url=image_url,
            span_context=span,
        )
        texts = []
        reasoning_contents = []
        think_contents = None
        token_usage = {}
        # 历史记录
        processed_history = system_user_msg.processed_history
        # 调用ChatAI的achat方法进行对话交互，支持流式输出和非流式输出两种模式
        try:
            async for llm_response in chat_ai.achat(
                user_message=user_message,
                event_log_node_trace=event_log_node_trace,
                span=span,
                flow_id=flow_id,
                extra_params=self.extraParams,
                timeout=(
                    self.retry_config.timeout
                    if self.retry_config.should_retry
                    else None
                ),
                search_disable=self.searchDisable,
            ):
                # LLM响应原始信息
                msg = llm_response.msg
                # 获取当前LLM响应的错误码、响应状态、响应内容、推理内容、token使用情况
                code, status, content, reasoning_content, token_usage = (
                    self._get_chat_ai().decode_message(msg)
                )
                if code == 0:
                    if reasoning_content:
                        reasoning_contents.append(reasoning_content)
                    # 如果是流式输出，且响应格式不是纯JSON格式
                    if stream and self.respFormat != RespFormatEnum.JSON.value:
                        await self.put_llm_content(
                            node_id=self.node_id,
                            model_name=self.domain,
                            variable_pool=variable_pool,
                            msg_or_end_node_deps=msg_or_end_node_deps or {},
                            llm_content=msg,
                        )
                    texts.append(content if content else "")
                    if status in [
                        SparkLLMStatus.END.value, # Spark llm执行结束
                        ChatStatus.FINISH_REASON.value, # 会话正常结束
                    ]:
                        token_usage = token_usage
                        break
                    # 如果当前LLM是openai,且有响应状态 但响应状态不是节点结束状态 或者是 返回了finish_reason字段 不为”stop“,则说明出现了执行异常
                    if (
                        self.source == ModelProviderEnum.OPENAI.value
                        and status
                        and status
                        not in [
                            SparkLLMStatus.END.value,
                            ChatStatus.FINISH_REASON.value,
                        ]
                    ):
                        # Exception case: finish_reason has value but not "stop", report the issue
                        # For example, openai-gpt-4o gives "length" when max_token is very small
                        raise CustomException(err_code=CodeEnum.OPEN_AI_REQUEST_ERROR)
                else:
                    raise CustomException(
                        err_code=CodeConvert.sparkCode(code),
                        cause_error=json.dumps(msg, ensure_ascii=False),
                    )
            # 响应内容
            if texts:
                res = "".join(texts)
                span.add_info_events({"spark_llm_chat_result": "".join(texts)})
                # 思考内容
                think_contents = "".join(reasoning_contents)
                span.add_info_events(
                    {"spark_llm_reasoning_content": "".join(think_contents)}
                )
                return token_usage, res, think_contents, processed_history
            else:
                span.add_error_event("result is null")
                raise CustomException(
                    err_code=CodeEnum.SPARK_REQUEST_ERROR,
                    err_msg="LLM returned empty result",
                    cause_error="LLM returned empty result",
                )
        except Exception as e:
            raise e

    """
    流式分发，一旦接收到第一个Token，调用set_stream_node_has_sent_first_token方法标记，并将内容放入对应的消息队列中，供依赖该节点的Msg或End节点消费，同时告诉引擎节点成功执行
    """
    async def put_llm_content(
        self,
        node_id: str,
        model_name: str,
        variable_pool: VariablePool,
        msg_or_end_node_deps: Dict[str, MsgOrEndDepInfo],
        llm_content: dict,
    ) -> None:
        """
        Put LLM response content into the streaming queue.

        This method handles the streaming output by putting LLM response
        content into the appropriate streaming queues for dependent nodes.

        :param node_id: ID of the current node
        :param model_name: Name of the model that generated the content
        :param variable_pool: Pool containing variables and streaming data
        :param msg_or_end_node_deps: Dependencies on message or end nodes
        :param llm_content: LLM response content to be streamed
        :return: None
        """
        try:
            # 变量池的流式节点首token输出标记，如果当前流式节点标记: 还没有发送第一个token，
            if not variable_pool.get_stream_node_has_sent_first_token(node_id):
                # 设置当前节点标记为: 已经发送第一个token
                variable_pool.set_stream_node_has_sent_first_token(node_id)
            # 流式节点的首token输出标记，如果当前节点的首token输出标记没有被设置，则设置该节点，Event.set()
            if not self.stream_node_first_token.is_set():
                self.stream_node_first_token.set()

            if not msg_or_end_node_deps:
                return
            if not variable_pool.stream_data:
                return

            for msg_end_node, info in msg_or_end_node_deps.items():
                data_dep = info.data_dep
                if node_id in data_dep:
                    await variable_pool.stream_data[msg_end_node][node_id].put(
                        StreamOutputMsg(domain=model_name, llm_response=llm_content)
                    )
        except Exception as e:
            raise e
