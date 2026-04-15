"""
DSL Engine Module

This module provides the core workflow execution engine that processes workflow DSL (Domain Specific Language)
and executes nodes in a distributed, asynchronous manner. It includes error handling, retry mechanisms,
and various execution strategies for different node types.
"""

import asyncio
import pickle
import time
from abc import ABC, abstractmethod
from asyncio.tasks import Task
from typing import Any, Dict, List, Optional, Set, Tuple

from pydantic import BaseModel, Field

from workflow.consts.engine.chat_status import ChatStatus, SparkLLMStatus
from workflow.consts.engine.error_handler import ErrorHandler
from workflow.consts.engine.model_provider import ModelProviderEnum
from workflow.consts.engine.value_type import ValueType
from workflow.domain.entities.chat import HistoryItem
from workflow.engine.callbacks.callback_handler import ChatCallBacks
from workflow.engine.entities.chains import Chains, SimplePath
from workflow.engine.entities.msg_or_end_dep_info import MsgOrEndDepInfo
from workflow.engine.entities.node_entities import (
    CONTINUE_ON_ERROR_NOT_STREAM_NODE_TYPE,
    CONTINUE_ON_ERROR_STREAM_NODE_TYPE,
    NodeType,
)
from workflow.engine.entities.node_running_status import NodeRunningStatus
from workflow.engine.entities.output_mode import EndNodeOutputModeEnum
from workflow.engine.entities.retry_config import RetryConfig
from workflow.engine.entities.variable_pool import VariablePool
from workflow.engine.entities.workflow_dsl import Edge, Node, NodeRef, WorkflowDSL
from workflow.engine.node import NodeFactory, SparkFlowEngineNode
from workflow.engine.nodes.base_node import BaseNode
from workflow.engine.nodes.entities.node_run_result import (
    NodeRunResult,
    WorkflowNodeExecutionStatus,
)
from workflow.exception.e import CustomException, CustomExceptionInterrupt
from workflow.exception.errors.err_code import CodeEnum
from workflow.extensions.otlp.log_trace.workflow_log import WorkflowLog
from workflow.extensions.otlp.trace.span import Span
from workflow.infra.providers.llm.iflytek_spark.schemas import StreamOutputMsg

"""
上下文实体类，集中化存储一个工作流在“从开始->结束”整个生命周期内的所有动态数据、运行状态、依赖关系、控制句柄等
"""
class WorkflowEngineCtx(BaseModel):
    """
    Workflow engine execution context.

    Contains all necessary state and configuration for workflow execution,
    including variable pool, node status, dependencies, and execution chains.
    """

    # 全局变量池，存储各节点的输出数据
    variable_pool: VariablePool

    # 迭代节点的引擎实例
    iteration_engine: Dict[str, "WorkflowEngine"] = Field(default_factory=dict)

    # Message and end node 的依赖信息:
    """
    node_dep:逻辑依赖的上游节点ID
    data_dep:数据依赖的上游节点ID
    data_dep_path_info:从数据依赖节点到当前节点的路径上是否存在可达路径
    """
    msg_or_end_node_deps: Dict[str, MsgOrEndDepInfo] = Field(default_factory=dict)

    # 节点的生命周期状态
    node_run_status: Dict[str, NodeRunningStatus] = Field(default_factory=dict)

    # 已实例化的节点缓存
    built_nodes: Dict[str, SparkFlowEngineNode] = Field(default_factory=dict)

    # 节点的拓扑连接链
    chains: Chains

    # 上下文创建的时间戳，用于监控和日志记录
    build_timestamp: int = int(time.time())

    # 回调处理器
    callback: ChatCallBacks = None  # type: ignore
    # 日志追踪
    event_log_trace: WorkflowLog = None  # type: ignore

    # 问答节点的异步锁，确保问答节点的串行执行
    qa_node_lock: asyncio.Lock = None  # type: ignore
    # 结束信号标志，工作流执行完成后设置该事件
    end_complete: asyncio.Event = None  # type: ignore

    # 运行结果列表,记录每个节点的执行结果，按照执行顺序追加
    responses: list[NodeRunResult] = Field(default_factory=list)
    # 深度优先搜索执行任务列表
    dfs_tasks: list[Task] = Field(default_factory=list)

    class Config:
        arbitrary_types_allowed = True


class ExceptionHandlerBase(ABC):
    """
    Abstract base class for exception handlers.

    Implements the Chain of Responsibility pattern for handling different types
    of exceptions during workflow execution.
    """

    def __init__(self) -> None:
        self.next_handler: Optional["ExceptionHandlerBase"] = None

    def set_next(self, handler: "ExceptionHandlerBase") -> "ExceptionHandlerBase":
        """
        Set the next handler in the chain.

        :param handler: The next exception handler in the chain
        :return: The handler that was set (for method chaining)
        """
        self.next_handler = handler
        return handler

    @abstractmethod
    async def handle(
        self,
        error: Exception,
        node: SparkFlowEngineNode,
        workflow_engine_ctx: WorkflowEngineCtx,
        attempt: int,
        span: Span,
    ) -> Tuple[Optional[NodeRunResult], bool]:
        """
        Handle an exception that occurred during node execution.

        :param error: The exception that occurred
        :param node: The node where the error occurred
        :param workflow_engine_ctx: The workflow execution context
        :param attempt: Current attempt number (0-based)
        :param span: Tracing span for observability
        :return: Tuple of (handling result, whether to continue processing)
        """
        pass


class TimeoutErrorHandler(ExceptionHandlerBase):
    """
    Handler for timeout errors during node execution.

    Specifically handles asyncio.TimeoutError exceptions and prevents
    further processing in the chain.
    """

    async def handle(
        self,
        error: Exception,
        node: SparkFlowEngineNode,
        workflow_engine_ctx: WorkflowEngineCtx,
        attempt: int,
        span: Span,
    ) -> Tuple[Optional[NodeRunResult], bool]:
        """
        Handle timeout errors.

        :param error: The exception that occurred
        :param node: The node where the error occurred
        :param workflow_engine_ctx: The workflow execution context
        :param attempt: Current attempt number
        :param span: Tracing span for observability
        :return: Tuple of (None, False) for timeout errors, or delegate to next handler
        """
        if isinstance(error, asyncio.TimeoutError):
            return None, False  # Do not continue processing, raise directly

        if self.next_handler:
            return await self.next_handler.handle(
                error, node, workflow_engine_ctx, attempt, span
            )

        return None, False


class CustomExceptionInterruptHandler(ExceptionHandlerBase):
    """
    Handler for custom exception interrupts.

    Handles CustomExceptionInterrupt exceptions by logging the error,
    updating node status, and triggering appropriate callbacks.
    """

    async def handle(
        self,
        error: Exception,
        node: SparkFlowEngineNode,
        workflow_engine_ctx: WorkflowEngineCtx,
        attempt: int,
        span: Span,
    ) -> Tuple[Optional[NodeRunResult], bool]:
        """
        Handle custom exception interrupts.

        :param error: The exception that occurred
        :param node: The node where the error occurred
        :param workflow_engine_ctx: The workflow execution context
        :param attempt: Current attempt number
        :param span: Tracing span for observability
        :return: Tuple of (None, False) for interrupt exceptions, or delegate to next handler
        """
        if isinstance(error, CustomExceptionInterrupt):
            # Log error and raise exception
            event_log_trace = workflow_engine_ctx.event_log_trace

            span.add_error_event(str(error))
            span.record_exception(error)
            event_log_trace.add_node_log([node.node_log])
            node.node_log.running_status = False
            node.node_log.add_error_log(error.message)
            node.node_log.set_end()

            await workflow_engine_ctx.callback.on_node_end(
                node_id=node.node_id,
                alias_name=node.node_alias_name,
                error=error,
            )

            return None, False  # Do not continue processing

        if self.next_handler:
            return await self.next_handler.handle(
                error, node, workflow_engine_ctx, attempt, span
            )

        return None, False


class RetryableErrorHandler(ExceptionHandlerBase):
    """
    Handler for retryable errors during node execution.

    Handles CustomException instances with retry logic, including checking
    for first token sent status and applying different error strategies.
    """

    async def handle(
        self,
        error: Exception,
        node: SparkFlowEngineNode,
        workflow_engine_ctx: WorkflowEngineCtx,
        attempt: int,
        span: Span,
    ) -> Tuple[Optional[NodeRunResult], bool]:
        """
        Handle retryable errors.

        :param error: The exception that occurred
        :param node: The node where the error occurred
        :param workflow_engine_ctx: The workflow execution context
        :param attempt: Current attempt number
        :param span: Tracing span for observability
        :return: Tuple of (result, should_retry) for retryable errors, or delegate to next handler
        """
        if isinstance(error, CustomException):
            retry_config = node.node_instance.retry_config
            max_retries = retry_config.max_retries

            # Check if first token has been sent
            has_sent_first_token = (
                workflow_engine_ctx.variable_pool.get_stream_node_has_sent_first_token(
                    node.node_id
                )
            )

            if has_sent_first_token:
                # If first token was sent, interrupt immediately without fallback logic
                return await self._handle_interruption(
                    error, node, workflow_engine_ctx, span
                )

            if attempt >= max_retries:
                # Maximum retries reached, handle according to error strategy
                return await self._handle_final_retry(
                    error, node, workflow_engine_ctx, span
                )

            # Can continue retrying
            return None, True

        if self.next_handler:
            return await self.next_handler.handle(
                error, node, workflow_engine_ctx, attempt, span
            )

        return None, False

    async def _handle_interruption(
        self,
        error: CustomException,
        node: SparkFlowEngineNode,
        workflow_engine_ctx: WorkflowEngineCtx,
        span: Span,
    ) -> Tuple[Optional[NodeRunResult], bool]:
        """
        Handle interruption scenario.

        :param error: The custom exception that occurred
        :param node: The node where the error occurred
        :param workflow_engine_ctx: The workflow execution context
        :param span: Tracing span for observability
        :return: Tuple of (None, False) indicating no result and no retry
        """

        span.add_error_event(str(error))
        span.record_exception(error)
        workflow_engine_ctx.event_log_trace.add_node_log([node.node_log])
        node.node_log.running_status = False
        node.node_log.add_error_log(error.message)
        node.node_log.set_end()

        await workflow_engine_ctx.callback.on_node_end(
            node_id=node.node_id,
            alias_name=node.node_alias_name,
            error=error,
        )

        return None, False

    async def _handle_final_retry(
        self,
        error: CustomException,
        node: SparkFlowEngineNode,
        workflow_engine_ctx: WorkflowEngineCtx,
        span: Span,
    ) -> Tuple[Optional[NodeRunResult], bool]:
        """
        Handle final retry failure scenario.

        :param error: The custom exception that occurred
        :param node: The node where the error occurred
        :param workflow_engine_ctx: The workflow execution context
        :param span: Tracing span for observability
        :return: Tuple of (result, fail_branch) based on error strategy
        """
        retry_config = node.node_instance.retry_config
        error_strategy = retry_config.error_strategy

        if error_strategy == ErrorHandler.CustomReturn.value:
            # Return custom content
            return await self._create_custom_return_result(
                node, workflow_engine_ctx, error, retry_config.custom_output, span
            )
        elif error_strategy == ErrorHandler.FailBranch.value:
            # Execute failure branch
            return await self._create_fail_branch_result(
                node, workflow_engine_ctx, error, span
            )
        else:
            # Interrupt execution
            return await self._handle_interruption(
                error, node, workflow_engine_ctx, span
            )

    async def _create_custom_return_result(
        self,
        node: SparkFlowEngineNode,
        workflow_engine_ctx: WorkflowEngineCtx,
        error: CustomException,
        custom_output: Dict[str, Any],
        span: Span,
    ) -> Tuple[NodeRunResult, bool]:
        """
        Create custom return result for error handling.

        :param node: The node where the error occurred
        :param workflow_engine_ctx: The workflow execution context
        :param error: The custom exception that occurred
        :param custom_output: Custom output to return
        :param span: Tracing span for observability
        :return: Tuple of (NodeRunResult, False) indicating success with custom output
        """

        # Build input dictionary
        input_dict = {}
        for input_key in node.node_instance.input_identifier:
            input_value = workflow_engine_ctx.variable_pool.get_variable(
                node_id=node.node_id, key_name=input_key, span=span
            )
            input_dict.update({input_key: input_value})

        # Create result
        run_result = NodeRunResult(
            status=WorkflowNodeExecutionStatus.SUCCEEDED,
            inputs=input_dict,
            outputs=custom_output,
            error_outputs={
                "errorCode": error.code,
                "errorMessage": error.message,
            },
            node_id=node.node_id,
            alias_name=node.node_alias_name,
            node_type=node.node_type,
        )

        # Update variable pool
        output_json = {**run_result.outputs, **run_result.error_outputs}
        output_keys = list(output_json.keys())

        try:
            workflow_engine_ctx.variable_pool.add_variable(
                run_result.node_id,
                output_keys,
                run_result,
                span=span,
            )
        except Exception as err:
            raise CustomException(
                err_code=CodeEnum.VARIABLE_POOL_SET_PARAMETER_ERROR,
                err_msg=f"Node name: {node.node_id}, error message: {err}",
                cause_error=f"Node name: {node.node_id}, error message: {err}",
            ) from err

        # Handle special logic for streaming nodes
        await self._handle_stream_node_error_output(
            node, workflow_engine_ctx, run_result
        )

        # Callback for node end
        await workflow_engine_ctx.callback.on_node_end(
            node_id=node.node_id,
            alias_name=node.node_alias_name,
            message=run_result,
        )

        return run_result, False

    async def _create_fail_branch_result(
        self,
        node: SparkFlowEngineNode,
        workflow_engine_ctx: WorkflowEngineCtx,
        error: CustomException,
        span: Span,
    ) -> Tuple[NodeRunResult, bool]:
        """
        Create failure branch result.

        :param node: The node where the error occurred
        :param workflow_engine_ctx: The workflow execution context
        :param error: The custom exception that occurred
        :param span: Tracing span for observability
        :return: Tuple of (NodeRunResult, False) indicating failure branch result
        """
        return await self._create_custom_return_result(
            node, workflow_engine_ctx, error, {}, span
        )

    async def _handle_stream_node_error_output(
        self,
        node: SparkFlowEngineNode,
        workflow_engine_ctx: WorkflowEngineCtx,
        run_result: NodeRunResult,
    ) -> None:
        """
        Handle error output for streaming nodes.

        :param node: The node where the error occurred
        :param workflow_engine_ctx: The workflow execution context
        :param run_result: The node run result
        :return: None
        """
        node_type = node.node_id.split("::")[0]
        if node_type not in CONTINUE_ON_ERROR_STREAM_NODE_TYPE:
            return

        # Send error message for each streaming data key
        for key in workflow_engine_ctx.variable_pool.stream_data:
            for stream_node_id in workflow_engine_ctx.variable_pool.stream_data[key]:
                if stream_node_id == run_result.node_id:
                    llm_content = self._get_error_llm_content(node_type, node)

                    domain = (
                        node.node_instance.domain
                        if hasattr(node.node_instance, "domain")
                        else ""
                    )
                    await workflow_engine_ctx.variable_pool.stream_data[key][
                        run_result.node_id
                    ].put(
                        StreamOutputMsg(
                            domain=domain,
                            llm_response=llm_content,
                            exception_occurred=True,
                        )
                    )

    def _get_error_llm_content(
        self, node_type: str, node: SparkFlowEngineNode
    ) -> Dict[str, Any]:
        """
        Get LLM content for error scenarios.

        :param node_type: The type of the node
        :param node: The node instance
        :return: Dictionary containing error LLM content
        """
        if node_type == NodeType.AGENT.value:
            return {
                "code": -1,
                "choices": [{"finish_reason": ChatStatus.FINISH_REASON.value}],
            }
        elif node_type == NodeType.KNOWLEDGE_PRO.value:
            return {
                "code": -1,
                "finish_reason": ChatStatus.FINISH_REASON.value,
            }
        elif node_type == NodeType.FLOW.value:
            return {
                "code": -1,
                "choices": [{"finish_reason": ChatStatus.FINISH_REASON.value}],
            }
        elif node_type == NodeType.LLM.value:
            model_source = (
                node.node_instance.source
                if hasattr(node.node_instance, "source")
                else ModelProviderEnum.XINGHUO.value
            )

            if model_source == ModelProviderEnum.XINGHUO.value:
                return {
                    "header": {
                        "code": -1,
                        "status": SparkLLMStatus.END.value,
                    },
                    "payload": {"choices": {"text": [{}]}},
                }
            elif model_source == ModelProviderEnum.OPENAI.value:
                return {
                    "code": -1,
                    "choices": [{"finish_reason": ChatStatus.FINISH_REASON.value}],
                }

        return {"code": -1}


 class GeneralErrorHandler(ExceptionHandlerBase):
    """
    General error handler for unhandled exceptions.

    Handles any exceptions that are not caught by more specific handlers,
    logging the error and creating appropriate custom exceptions.
    """

    async def handle(
        self,
        error: Exception,
        node: SparkFlowEngineNode,
        workflow_engine_ctx: WorkflowEngineCtx,
        attempt: int,
        span: Span,
    ) -> Tuple[Optional[NodeRunResult], bool]:
        """
        Handle general errors.

        :param error: The exception that occurred
        :param node: The node where the error occurred
        :param workflow_engine_ctx: The workflow execution context
        :param attempt: Current attempt number
        :param span: Tracing span for observability
        :return: Tuple of (None, False) indicating no result and no retry
        """

        span.add_error_event(f"{error}")
        node.node_log.add_error_log(f"{error}")
        workflow_engine_ctx.event_log_trace.add_node_log([node.node_log])
        node.node_log.running_status = False
        node.node_log.set_end()

        custom_error = CustomException(
            CodeEnum.NODE_RUN_ERROR, err_msg=f"{error}", cause_error=f"{error}"
        )

        await workflow_engine_ctx.callback.on_node_end(
            node_id=node.node_id, alias_name=node.node_alias_name, error=custom_error
        )

        return None, False


class ErrorHandlerChain:
    """
    Error handling chain using Chain of Responsibility pattern.

    Manages a chain of error handlers that process exceptions in sequence,
    with each handler having the opportunity to handle specific error types.
    """

    def __init__(self) -> None:
        self.chain = self._build_chain()

    def _build_chain(self) -> ExceptionHandlerBase:
        """
        Build the error handling chain.

        :return: The first handler in the chain
        """
        timeout_handler = TimeoutErrorHandler()
        interrupt_handler = CustomExceptionInterruptHandler()
        retry_handler = RetryableErrorHandler()
        general_handler = GeneralErrorHandler()

        # Build the responsibility chain
        timeout_handler.set_next(interrupt_handler).set_next(retry_handler).set_next(
            general_handler
        )

        return timeout_handler

    async def handle_error(
        self,
        error: Exception,
        node: SparkFlowEngineNode,
        workflow_engine_ctx: WorkflowEngineCtx,
        attempt: int,
        span: Span,
    ) -> Tuple[Optional[NodeRunResult], bool]:
        """
        Handle an error using the error handling chain.

        :param error: The exception that occurred
        :param node: The node where the error occurred
        :param workflow_engine_ctx: The workflow execution context
        :param attempt: Current attempt number
        :param span: Tracing span for observability
        :return: Tuple of (handling result, whether to continue retrying)
        """
        return await self.chain.handle(error, node, workflow_engine_ctx, attempt, span)


class NodeExecutionStrategy(ABC):
    """
    Abstract base class for node execution strategies.

    Defines the interface for different execution strategies that can be
    applied to different types of nodes during workflow execution.
    """

    @abstractmethod
    async def execute_node(
        self,
        node: SparkFlowEngineNode,
        engine_ctx: WorkflowEngineCtx,
        span: Span,
    ) -> NodeRunResult:
        """
        Execute a node using this strategy.

        :param node: The node to execute
        :param engine_ctx: The execution context
        :param span: Tracing span for observability
        :return: NodeRunResult containing the execution result
        """
        pass

    @abstractmethod
    def can_handle(self, node_type: str) -> bool:
        """
        Check if this strategy can handle the given node type.

        :param node_type: The type of the node
        :return: True if this strategy can handle the node type, False otherwise
        """
        pass

"""
并发执行
"""
class DefaultNodeExecutionStrategy(NodeExecutionStrategy):
    """
    Default node execution strategy.

    Provides standard execution logic for most node types, setting the
    processing status and calling the node's async_call method.
    """
    """
    调用节点执行
    """
    async def execute_node(
        self,
        node: SparkFlowEngineNode,
        engine_ctx: WorkflowEngineCtx,
        span: Span,
    ) -> NodeRunResult:
        """
        Execute node using default logic.

        :param node: The node to execute
        :param engine_ctx: The execution context
        :param span: Tracing span for observability
        :return: NodeRunResult containing the execution result
        """
        # 设置当前节点为processing状态
        engine_ctx.node_run_status[node.node_id].processing.set()
        return await node.async_call(
            variable_pool=engine_ctx.variable_pool,
            callbacks=engine_ctx.callback,
            span=span,
            iteration_engine=engine_ctx.iteration_engine,
            event_log_trace=engine_ctx.event_log_trace,
            msg_or_end_node_deps=engine_ctx.msg_or_end_node_deps,
            node_run_status=engine_ctx.node_run_status,
            chains=engine_ctx.chains,
            built_nodes=engine_ctx.built_nodes,
        )

    def can_handle(self, node_type: str) -> bool:
        """
        Default strategy can handle all node types.

        :param node_type: The type of the node
        :return: Always returns True
        """
        return True

"""
问答节点，相当于在默认节点执行的基础上添加了一个锁，确保问答节点的串行执行
"""
class QuestionAnswerNodeStrategy(NodeExecutionStrategy):
    """
    Execution strategy for question-answer nodes.

    Ensures serial execution of question-answer nodes by using a lock
    to prevent concurrent execution.
    """

    async def execute_node(
        self,
        node: SparkFlowEngineNode,
        engine_ctx: WorkflowEngineCtx,
        span: Span,
    ) -> NodeRunResult:
        """
        Execute question-answer node with lock to ensure serial execution.

        :param node: The node to execute
        :param engine_ctx: The execution context
        :param span: Tracing span for observability
        :return: NodeRunResult containing the execution result
        """
        # 问答节点的异步锁，确保问答节点的串行执行
        qa_node_lock = engine_ctx.qa_node_lock
        async with qa_node_lock:
            return await DefaultNodeExecutionStrategy().execute_node(
                node, engine_ctx, span
            )

    def can_handle(self, node_type: str) -> bool:
        """
        Handle question-answer node type.

        :param node_type: The type of the node
        :return: True if the node type is QUESTION_ANSWER, False otherwise
        """
        return node_type == NodeType.QUESTION_ANSWER.value


class NodeExecutionStrategyManager:
    """
    Manager for node execution strategies.

    Manages a collection of execution strategies and provides the appropriate
    strategy for a given node type using the Strategy pattern.
    """
    """
    节点执行策略：问答节点要串行执行; 其他节点默认执行
    """
    def __init__(self) -> None:
        self.strategies = [
            QuestionAnswerNodeStrategy(),
            DefaultNodeExecutionStrategy(),  # Default strategy placed last
        ]
    """
    如果是问答节点，返回问答节点策略；其他节点，返回默认节点策略
    """
    def get_strategy(self, node_type: str) -> NodeExecutionStrategy:
        """
        Get the appropriate execution strategy for a node type.

        :param node_type: The type of the node
        :return: The appropriate execution strategy for the node type
        """
        for strategy in self.strategies:
            if strategy.can_handle(node_type):
                return strategy

        # If no suitable strategy is found, return the default strategy
        return DefaultNodeExecutionStrategy()


class WorkflowEngine(BaseModel):
    """
    Main workflow execution engine.

    Orchestrates the execution of workflow nodes using depth-first search,
    manages error handling, retry mechanisms, and provides various execution
    strategies for different node types.
    """
    # 引擎上下文，包含变量池、节点状态、依赖关系等执行所需的全部状态和配置
    engine_ctx: WorkflowEngineCtx = None

    # 起始节点
    sparkflow_engine_node: SparkFlowEngineNode

    # 需要SSE流式输出的节点ID集合
    support_stream_node_ids: set = Field(default_factory=set)

    # 节点ID与最大Token消耗的映射表
    node_max_token: dict = Field(default_factory=dict)

    # 工作流的原始定义
    workflow_dsl: WorkflowDSL

    # 结束节点的输出模式
    end_node_output_mode: EndNodeOutputModeEnum = EndNodeOutputModeEnum.VARIABLE_MODE
    # 决策管理器，决定不同节点的具体执行算法
    strategy_manager: NodeExecutionStrategyManager
    # 错误处理链，实现重试机制和异常捕获
    error_handler_chain: ErrorHandlerChain

    class Config:
        arbitrary_types_allowed = True

    def  __init__(self, **data: Any) -> None:
        super().__init__(
            strategy_manager=NodeExecutionStrategyManager(),
            error_handler_chain=ErrorHandlerChain(),
            **data,
        )
    """
    执行引擎调度入口
    """
    async def async_run(
        self,
        inputs: dict,
        span: Span,
        callback: ChatCallBacks,
        history: list,
        history_v2: list[HistoryItem],
        event_log_trace: WorkflowLog,
    ) -> NodeRunResult:
        """
        Execute the workflow asynchronously.

        :param inputs: Input parameters for the workflow
        :param span: Tracing span for observability
        :param callback: Callback handler for workflow events
        :param history: Historical conversation data
        :param history_v2: Historical conversation data (version 2)
        :param event_log_trace: Event log trace for workflow execution tracking
        :return: NodeRunResult containing the final execution result
        """

        with span.start("engine_async_run") as span_context:
            # 初始化全局异步锁和事件
            if self.sparkflow_engine_node.node_id.startswith(NodeType.START.value):
                self.engine_ctx.qa_node_lock = asyncio.Lock()
                for _, iter_eng in self.engine_ctx.iteration_engine.items():
                    iter_eng.engine_ctx.qa_node_lock = self.engine_ctx.qa_node_lock
            self.engine_ctx.end_complete = asyncio.Event()
            self.engine_ctx.callback = callback
            self.engine_ctx.event_log_trace = event_log_trace
            # 开始节点检查
            self._validate_start_node()
            # 将用户的inputs、history、span、callback等信息放入全局上下文中，供后续节点执行时使用
            await self._initialize_variable_pool_with_start_node(
                inputs, span, callback, history, history_v2
            )

            # 执行工作流
            return await self._execute_workflow_internal(span_context)

    """
    执行工作流任务，返回工作流的End节点的结果 or 子循环的End节点的结果
    """
    async def _execute_workflow_internal(self, span: Span) -> NodeRunResult:
        """
        Internal workflow execution logic.

        :param span: Tracing span for observability
        :return: NodeRunResult containing the final execution result
        """

        # 开始DFS循环检测执行节点
        await self._depth_first_search_execution(self.sparkflow_engine_node, span)

        # 等待工作流执行完成的信号，确保所有节点执行完成后才返回结果
        await self.engine_ctx.end_complete.wait()

        # 执行完dfs_tasks列表中的异步任务，确保所有节点的执行结果都已处理完毕
        await self._wait_all_tasks_completion(span)

        return self.engine_ctx.responses[-1]


    """
    针对非SSE 输出的节点 ( 除消息节点、结束节点外 )
    在节点正式开始执行业务逻辑前，先调用节点开始回调，通知外部系统该节点已经进入Processing状态，避免外部系统等待超过一定时间后认为节点执行失败
    """
    async def _handle_node_start_callback(
        self,
        node: SparkFlowEngineNode,
    ) -> None:
        """
        Handle node start callback.

        :param node: The node that is starting
        :return: None
        """
        node_type = node.node_id.split("::")[0]

        # For SSE interface and message nodes, let the message node control start and end frames
        if node_type in [
            NodeType.MESSAGE.value,
            NodeType.END.value,
        ]:
            return
        # 调用节点启动回调处理器
        await self.engine_ctx.callback.on_node_start(
            code=0, node_id=node.node_id, alias_name=node.node_alias_name
        )

    """
    查找当前节点的next_nodes中的活跃节点，返回 活跃节点列表 和 当前节点的执行结果
    """
    async def _execute_single_node(
        self,
        node: SparkFlowEngineNode,
        span_context: Span,
    ) -> Tuple[List[SparkFlowEngineNode], Optional[NodeRunResult]]:

        # 等待所有前继节点执行完成 或者存在链路没有没有被激活（分支场景），则不等待
        await self._wait_predecessor_nodes(node)

        run_result = None
        fail_branch = False

        # 当前节点没有进入Processing状态，没有其他链路激活过当前节点
        if not self.engine_ctx.node_run_status[node.node_id].processing.is_set():
            # 被数据依赖的消息节点提前进入Processing状态，避免等待
            await self._handle_message_node_dependencies(node, span_context)

            # 对于非SSE输出的节点，节点开始执行前调用CallBack，通知前端节点进入Processing状态
            await self._handle_node_start_callback(node)

            # 执行节点，返回 [run_result, 是否进入失败分支标志]
            run_result, fail_branch = await self._execute_node_with_retry(
                node, span_context
            )

            # 设置当前节点执行完成
            self.engine_ctx.node_run_status[node.node_id].complete.set()

        # 得到next_nodes中的: 活跃节点列表 和 不活跃节点列表
        next_active_nodes, next_inactive_nodes = await self._get_next_nodes(
            node, run_result, fail_branch
        )

        # 设置不活跃节点的链路为不活跃，并检查是否需要将不活跃节点设置为not_run状态
        if next_inactive_nodes:
            await self._handle_inactive_nodes(node, next_inactive_nodes, span_context)

        return next_active_nodes, run_result
    """
    设置当前节点到inactivate_nodes节点上所有分支的链路为不活跃;
    查看inactivate_nodes的所有链路是否都为不活跃，是则设置该节点为not_run状态
    """
    async def _handle_inactive_nodes(
        self,
        node: SparkFlowEngineNode,
        next_inactive_nodes: List[SparkFlowEngineNode],
        span_context: Span,
    ) -> None:
        """
        Handle inactive nodes.

        :param node: The current node
        :param next_inactive_nodes: List of nodes that should not be activated
        :param span_context: Tracing span for observability
        :return: None
        """
        not_run_node_ids = [n.id for n in next_inactive_nodes]
        await self._deactivate_node_paths(node.id, not_run_node_ids, span_context)
        await self._set_nodes_logical_run_status(not_run_node_ids, span_context)

    def _is_end_node(self, node: SparkFlowEngineNode) -> bool:
        """
        Check if the node is an end node.

        :param node: The node to check
        :return: True if the node is an end node, False otherwise
        """
        return node.node_id.startswith(NodeType.END.value) or node.node_id.startswith(
            NodeType.ITERATION_END.value
        )

    """
    识别end_node的输出结果，并将结果添加到engine_ctx.responses中，等待工作流执行完成后统一返回
    """
    async def _handle_end_node(
        self,
        task_result: Any,
    ) -> None:
        """
        Handle end node execution.

        :param task_result: containing the end node execution result
        :return: None
        """
        # 识别这是不是工作流的End节点的输出结果 或者是 子循环的End节点的输出结果，如果是，则将结果添加到engine_ctx.responses中，等待工作流执行完成后统一返回
        if (
            task_result
            and isinstance(task_result, NodeRunResult)
            and (
                task_result.node_id.startswith(NodeType.END.value)
                or task_result.node_id.startswith(NodeType.ITERATION_END.value)
            )
        ):
            self.engine_ctx.responses.append(task_result)

        return None

    """
    判断当前节点的下一个执行节点
    """
    async def _get_next_nodes(
        self,
        node: SparkFlowEngineNode,
        run_result: Optional[NodeRunResult],
        fail_branch: bool,
    ) -> Tuple[List[SparkFlowEngineNode], List[SparkFlowEngineNode]]:
        """
        Get the next batch of nodes to execute.

        :param node: The current node
        :param run_result: The result of the current node execution
        :param fail_branch: Whether the execution should follow the failure branch
        :return: Tuple of (active nodes, inactive nodes)
        """
        next_active_nodes, next_inactive_nodes = [], []
        node_type = node.id.split(":")[0]

        # 判断当前节点 是否是 分支节点
        branch_type = self._is_branch_node(node_type, node)

        # 如果节点执行失败，激活所有失败分支的节点，非失败分支的节点标记为不活跃
        if fail_branch:
            # Failure branch scenario
            next_active_nodes = node.get_fail_nodes()
            next_inactive_nodes = [
                item
                for item in node.get_next_nodes()
                if item not in node.get_fail_nodes()
            ]
        else:
            if branch_type:
                # Branch nodes need to select branch based on result
                if not run_result:
                    raise CustomException(
                        CodeEnum.ENG_RUN_ERROR,
                        err_msg="Branch node did not return result",
                    )
                # 读取run_result的分支选择字段，决定要走的next_node
                next_active_nodes = await self._handle_branch_node_logic(
                    node, run_result, node_type
                )
                # next_nodes中的其他node，均为不活跃节点
                next_inactive_nodes = [
                    n for n in node.next_nodes if n not in next_active_nodes
                ]
            else:
                # Regular node
                next_active_nodes = node.get_next_nodes()

            # 不活跃节点中加入失败分支节点
            next_inactive_nodes.extend(
                [
                    item
                    for item in node.get_fail_nodes()
                    if item not in next_active_nodes
                ]
            )

        return next_active_nodes, next_inactive_nodes

    """
    查找映射ID表，字段中存储要走的分支ID，没有就走默认分支ID，返回List[SparkFlowEngineNode]
    """
    async def _handle_branch_node_logic(
        self,
        node: SparkFlowEngineNode,
        run_result: NodeRunResult,
        node_type: str,
    ) -> List[SparkFlowEngineNode]:
        """
        Handle branch node logic.

        :param node: The branch node
        :param run_result: The result of the branch node execution
        :param node_type: The type of the node
        :return: List of next nodes to execute based on branch logic
        """
        # 查找run_result中的edge_source_handle字段，该字段中存储 要走的分支ID，如果没有就走default_chain默认分支
        edge_source_handle = run_result.dict().get(
            "edge_source_handle", "default_chain"
        )
        # 去节点对应的分支映射表
        intents = node.get_classify_class().get(edge_source_handle)

        # 兜底逻辑 (针对Decision Making节点)，如果LLM返回了一个表里没有的意图，则走default分支
        if node_type == NodeType.DECISION_MAKING.value and not intents:
            # 选择 default，默认节点
            intents = self._get_default_intent_chain(node)

        if not intents:
            raise CustomException(
                CodeEnum.ENG_RUN_ERROR,
                err_msg=f"Branch not found: {intents}",
            )

        # Select next nodes based on intent
        return [n for n in node.next_nodes if n.id in intents]

    """
    查找决策节点的默认分支节点ID，决策节点的默认分支在intentChains里配置了name为default的分支
    """
    def _get_default_intent_chain(
        self, node: SparkFlowEngineNode
    ) -> Optional[List[str]]:
        """
        Get the default intent chain.

        :param node: The node to get the default intent chain for
        :return: List of default intent chain node IDs, or None if not found
        """
        intent_chains = (
            node.node_instance.intentChains
            if hasattr(node.node_instance, "intentChains")
            else []
        )

        for intent in intent_chains:
            if intent.get("name", "") == "default":
                default_id = intent.get("id", "")
                return node.get_classify_class().get(default_id)

        return None

    """
    判断当前节点是否是分支节点（决策节点、问答节点、if-else节点），分流节点需要根据不同的执行结果走不同的分支
    问答节点：如果answerType是option，则表示分流执行；如果answerType是text，则表示正常执行，不进行分流    
    """
    def _is_branch_node(self, node_type: str, node: SparkFlowEngineNode) -> bool:
        """
        Check if the node is a branch node.

        :param node_type: The type of the node
        :param node: The node instance
        :return: True if the node is a branch node, False otherwise
        """
        if node_type in (NodeType.DECISION_MAKING.value, NodeType.IF_ELSE.value):
            return True

        if node_type == NodeType.QUESTION_ANSWER.value:
            instance = node.node_instance
            answer_type = instance.answerType if hasattr(instance, "answerType") else ""
            return answer_type == "option"

        return False

    """
    正式执行节点前，判断节点是否配置了重试机制或错误处理策略,返回执行结果和是否进入失败分支的状态
    """
    async def _execute_node_with_retry(
        self,
        node: SparkFlowEngineNode,
        span_context: Span,
    ) -> Tuple[NodeRunResult, bool]:
        """
        Execute node with retry mechanism.

        :param node: The node to execute
        :param span_context: Tracing span for observability
        :return: Tuple of (node run result, whether this is a failure branch)
        """
        node_type = node.node_id.split("::")[0]
        retry_config = node.node_instance.retry_config

        # Check if error handling is needed
        need_error_handling = (
            node_type
            in (
                CONTINUE_ON_ERROR_STREAM_NODE_TYPE
                + CONTINUE_ON_ERROR_NOT_STREAM_NODE_TYPE
            )
            and retry_config.should_retry
        )
        # 如果配置了重试机制和错误处理策略
        if need_error_handling:
            return await self._execute_with_error_handling(node, span_context)
        # 如果没有配置，直接执行节点，异常由外层捕获
        return await self._execute_without_error_handling(node, span_context)

    """
    执行没有写重试机制和错误处理策略的节点，直接抛出异常，由外部捕获
    """
    async def _execute_without_error_handling(
        self,
        node: SparkFlowEngineNode,
        span_context: Span,
    ) -> Tuple[NodeRunResult, bool]:
        """
        Execute node without error handling.

        :param node: The node to execute
        :param span_context: Tracing span for observability
        :return: Tuple of (node run result, False for no failure branch)
        """

        error: CustomException | None = None
        try:
            strategy = self.strategy_manager.get_strategy(node.node_id.split("::")[0])
            # 执行节点, 等待结果, 设置超时时间, 超时则抛出TimeoutError, 由外部捕获
            run_result = await asyncio.wait_for(
                strategy.execute_node(node, self.engine_ctx, span_context),
                timeout=node.node_instance._private_config.timeout,
            )
            return run_result, False
        except Exception as err:
            """
            外部由CustomException逻辑统一处理
            """
            if isinstance(err, CustomException):
                error = err
            else:
                error = CustomException(CodeEnum.NODE_RUN_ERROR, cause_error=err)
        finally:
            # 触发异常，则取消所有正在执行的节点，调用节点结束回调，并抛出异常，由外层捕获
            if error:
                current_task = asyncio.current_task()
                for task in self.engine_ctx.dfs_tasks:
                    # 避免取消掉current_task，因为current_task需要调用callback回调函数
                    if current_task and task == current_task:
                        continue
                    task.cancel()
                await self.engine_ctx.callback.on_node_end(
                    node_id=node.node_id,
                    alias_name=node.node_alias_name,
                    error=error,
                )
                raise error
        raise RuntimeError("Unexpected end of execute without error handling")

    """
    实现重试+分流执行+异常拦截的完整错误处理逻辑，返回异步元组[NodeRunResult(节点运行结果对象),bool(是否进入失败分支标志)]
    """
    async def _execute_with_error_handling(
        self,
        node: SparkFlowEngineNode,
        span_context: Span,
    ) -> Tuple[NodeRunResult, bool]:
        """
        Execute node with error handling and retry mechanism.

        :param node: The node to execute
        :param span_context: Tracing span for observability
        :return: Tuple of (node run result, whether this is a failure branch)
        """
        retry_config = node.node_instance.retry_config
        max_retries = retry_config.max_retries
        node_type = node.node_id.split("::")[0]

        for attempt in range(max_retries + 1):
            try:
                # 节点为非流式输出节点，则问答节点执行问答节点策略；默认节点执行默认节点策略
                if node_type in CONTINUE_ON_ERROR_NOT_STREAM_NODE_TYPE:
                    run_result = await self._execute_non_stream_node(
                        node, span_context, retry_config
                    )
                # 节点为流式输出节点，执行流式节点策略，包含失败节点取消竞争策略
                else:
                    run_result = await self._execute_stream_node(node, span_context)

                # Check execution result
                if run_result.status == WorkflowNodeExecutionStatus.SUCCEEDED:
                    return run_result, False

                # If not successful status, raise exception to enter retry logic
                raise CustomException(
                    CodeEnum.NODE_RUN_ERROR,
                    err_msg=f"{run_result.error}",
                    cause_error=f"{run_result.error}",
                )

            except Exception as error:
                # Use chain of responsibility to handle errors
                result, should_retry = await self.error_handler_chain.handle_error(
                    error, node, self.engine_ctx, attempt, span_context
                )

                if result is not None:
                    # Error handler returned a result
                    fail_branch = (
                        retry_config.error_strategy == ErrorHandler.FailBranch.value
                    )
                    return result, fail_branch

                if not should_retry:
                    # No need to retry, re-raise exception
                    raise error

        # Should not reach here
        raise RuntimeError("Unexpected end of retry loop")

    """
    执行非流式输出节点
    """
    async def _execute_non_stream_node(
        self,
        node: SparkFlowEngineNode,
        span_context: Span,
        retry_config: RetryConfig,
    ) -> NodeRunResult:
        """
        Execute non-streaming node with timeout.

        :param node: The node to execute
        :param span_context: Tracing span for observability
        :param retry_config: Retry configuration for the node
        :return: NodeRunResult containing the execution result
        """
        try:
            strategy = self.strategy_manager.get_strategy(node.node_id.split("::")[0])
            return await asyncio.wait_for(
                strategy.execute_node(node, self.engine_ctx, span_context),
                timeout=retry_config.timeout,
            )
        except asyncio.TimeoutError as e:
            raise CustomException(
                CodeEnum.NODE_RUN_ERROR,
                err_msg="Node execution timeout",
                cause_error="Node execution timeout",
            ) from e

    """
    执行流式输出节点
    """
    async def _execute_stream_node(
        self,
        node: SparkFlowEngineNode,
        span_context: Span,
    ) -> NodeRunResult:
        """
        Execute streaming node with failure node cancellation handling.

        :param node: The node to execute
        :param span_context: Tracing span for observability
        :return: NodeRunResult containing the execution result
        """

        # 流式节点的内部异步辅助函数，一旦模型输出了第一条Token，认为主路径成功，立即取消专门用于处理错误的异常分支
        async def wait_and_deactivate() -> None:
            # stream_node_first_token是一个异步Event,当LLM姐弟啊接收到第一帧响应时，调用.set()唤醒此处等待
            await node.node_instance.stream_node_first_token.wait()
            # 取消所有竞争的其他节点的链路
            cancel_error_node_ids = [
                n.id for n in node.fail_nodes if n not in node.next_nodes
            ]
            await self._deactivate_node_paths(
                node.id, cancel_error_node_ids, span_context
            )
            # 设置其他节点的逻辑运行状态为失败，避免同一节点的其他链路竞争执行
            await self._set_nodes_logical_run_status(
                cancel_error_node_ids, span_context
            )

        task = asyncio.create_task(wait_and_deactivate())
        self.engine_ctx.dfs_tasks.append(task)
        strategy = self.strategy_manager.get_strategy(node.node_id.split("::")[0])
        return await strategy.execute_node(node, self.engine_ctx, span_context)

    """
    DFS循环检测
    """
    async def _depth_first_search_execution(
        self,
        node: SparkFlowEngineNode,
        span: Span,
    ) -> None:
        """
        Execute node using depth-first search algorithm.

        :param node: The node to execute
        :param span: Tracing span for observability
        :return: None
        """
        with span.start() as dfs_span:
            # 判断当前节点是否已经执行,processing指节点 进入事件循环; pre-processing指任务还没有真正拿到时间片执行，避免同一个节点的多个任务竞争执行
            node_status = self.engine_ctx.node_run_status[node.node_id]
            if (
                node_status.processing.is_set()
                and not node_status.pre_processing.is_set()
            ):
                return

            try:
                # 执行节点，获得当前节点的next节点，和 当前节点的执行结果
                next_active_nodes, run_result = await self._execute_single_node(
                    node, dfs_span
                )

                # 创建Next_nodes的task任务，调用DFS执行
                await self._handle_node_execution_result(
                    next_active_nodes, run_result, dfs_span
                )

            except Exception as e:
                dfs_span.add_error_event(f"Node execution error: {e}")
                self.engine_ctx.end_complete.set()
                raise e

    """
    创建Next_nodes的task任务，调用DFS执行
    """
    async def _handle_node_execution_result(
        self,
        next_active_nodes: List[SparkFlowEngineNode],
        run_result: Optional[NodeRunResult],
        span_context: Span,
    ) -> None:
        """
        Handle node execution result and schedule next nodes.

        :param next_active_nodes: List of next nodes to execute
        :param run_result: Result of the current node execution
        :param span_context: Tracing span for observability
        :return: None
        """
        # 没有后继节点，工作流流程结束
        if not next_active_nodes:
            # No next nodes, set as successful and complete
            if run_result:
                run_result.status = WorkflowNodeExecutionStatus.SUCCEEDED
                self.engine_ctx.responses.append(run_result)
            self.engine_ctx.end_complete.set()
            return

        # 任务调度，启动后继节点的执行，使用深度优先搜索的方式，后继节点越早被发现，越早被执行
        for next_node in next_active_nodes:
            # 创建节点任务，节点进入事件循环
            if not self.engine_ctx.node_run_status[
                next_node.node_id
            ].start_with_thread.is_set():
                self.engine_ctx.node_run_status[
                    next_node.node_id
                ].start_with_thread.set()

                task = asyncio.create_task(
                    self._depth_first_search_execution(next_node, span_context)
                )
                self.engine_ctx.dfs_tasks.append(task)

    """
    取消掉其他竞争tasks,防止僵尸协程持续占用内存或竞争全局资源
    """
    async def _cancel_pending_task(self, tasks: Set[Task]) -> None:
        """
        Cancel all pending tasks and ensure they are awaited.

        :param tasks: List of asyncio tasks to cancel
        :return: None
        """
        if not tasks:
            return
        # 先将目标协程注入asyncio.CancelledError异常
        for task in tasks:
            task.cancel()
        # 等待所有杀死的tasks都处理完成，防止僵尸协程持续占用内存或竞争全局资源
        await asyncio.gather(*tasks, return_exceptions=True) # return_exceptions=True：捕获task抛出的CancelledError

    """
    确保dfs_tasks列表中的所有任务都执行完成，捕获异常并记录到span中，如果有异常则抛出异常
    """
    async def _wait_all_tasks_completion(self, span: Span) -> None:
        """
        Wait for all DFS tasks to complete.

        :param span: Tracing span for observability
        :return: None
        """
        if not self.engine_ctx.dfs_tasks:
            return

        """
        同步等待所有task都执行完 or 其中一个task任务抛出异常
        返回: done(已完成的任务)、pending(还在跑的任务)
        """
        done, pending = await asyncio.wait(
            self.engine_ctx.dfs_tasks, return_when=asyncio.FIRST_EXCEPTION
        )

        # 处理掉所有dfs_tasks中的任务
        await self._cancel_pending_task(pending)

        exceptions: List[Exception] = []

        # 执行结果采集与异常处理
        for task in done:
            try:
                if task.cancelled():
                    continue
                # 获取任务返回值，如果任务内部报错，这一步会抛出异常
                task_result = task.result()
                # 找出End节点的输出结果，并保存到工作流引擎的全局变量表中
                await self._handle_end_node(task_result)
            except Exception as e:
                exceptions.append(e)

        if not self.engine_ctx.responses:
            exceptions.append(
                CustomException(
                    CodeEnum.ENG_RUN_ERROR, err_msg="End node did not return result"
                )
            )

        if exceptions:
            for exception in exceptions:
                span.record_exception(exception)
            raise exceptions[0]
        return None

    """
    检查START_NODE是否是工作流的开始节点 or 子循环的开始节点
    """
    def _validate_start_node(self) -> None:
        """
        Validate that the start node is of correct type.

        :return: None
        :raises CustomException: If start node type is invalid
        """
        start_node_type = self.sparkflow_engine_node.id.split(":")[0]
        valid_start_types = [NodeType.START.value, NodeType.ITERATION_START.value]

        if start_node_type not in valid_start_types:
            raise CustomException(
                CodeEnum.ENG_RUN_ERROR,
                err_msg=f"Node:{self.sparkflow_engine_node.id} is not a start node",
            )

    """
    将用户输入的原始数据和历史对话，转化成引擎内部节点可以随时调用的“变量”
    """
    async def _initialize_variable_pool_with_start_node(
        self,
        inputs: Dict[str, Any],
        span: Span,
        callback: ChatCallBacks,
        history: List,
        history_v2: List[HistoryItem],
    ) -> None:
        """
        Initialize variable pool with start node inputs and history.

        :param inputs: Input parameters for the workflow
        :param span: Tracing span for observability
        :param callback: Callback handler for workflow events
        :param history: Historical conversation data
        :param history_v2: Historical conversation data (version 2)
        :return: None
        :raises CustomException: If initialization fails
        """
        try:
            self.engine_ctx.variable_pool.add_init_variable(
                node_id=self.sparkflow_engine_node.id,
                key_name_list=list(inputs.keys()),
                value=inputs,
                span=span,
            )
            self.engine_ctx.variable_pool.add_history(history)
            self.engine_ctx.variable_pool.add_init_history(history_v2)
        except Exception as e:
            ce = CustomException(
                err_code=CodeEnum.START_NODE_SCHEMA_ERROR,
                err_msg=str(e),
                cause_error=str(e),
            )
            await callback.on_node_end(
                node_id=self.sparkflow_engine_node.id,
                alias_name=self.sparkflow_engine_node.node_alias_name,
                error=ce,
            )
            raise ce from e

    def _get_error_llm_content(
        self, node_type: str, node: SparkFlowEngineNode
    ) -> Dict[str, Any]:
        """
        Get LLM content for error scenarios.

        :param node_type: The type of the node
        :param node: The node instance
        :return: Dictionary containing error LLM content
        """
        match node_type:
            case NodeType.AGENT.value:
                return {
                    "code": -1,
                    "choices": [{"finish_reason": ChatStatus.FINISH_REASON.value}],
                }
            case NodeType.KNOWLEDGE_PRO.value:
                return {
                    "code": -1,
                    "finish_reason": ChatStatus.FINISH_REASON.value,
                }
            case NodeType.FLOW.value:
                return {
                    "code": -1,
                    "choices": [{"finish_reason": ChatStatus.FINISH_REASON.value}],
                }
            case NodeType.LLM.value:
                model_source = (
                    node.node_instance.source
                    if hasattr(node.node_instance, "source")
                    else ModelProviderEnum.XINGHUO.value
                )
                match model_source:
                    case ModelProviderEnum.XINGHUO.value:
                        return {
                            "header": {
                                "code": -1,
                                "status": SparkLLMStatus.END.value,
                            },
                            "payload": {"choices": {"text": [{}]}},
                        }
                    case ModelProviderEnum.OPENAI.value:
                        return {
                            "code": -1,
                            "choices": [
                                {"finish_reason": ChatStatus.FINISH_REASON.value}
                            ],
                        }
            case _:
                return {"code": -1}
        return {"code": -1}

    """
    处理流式输出节点的消息节点依赖:
    某节点开始执行时，主动检查是否有Message节点等待当前节点的输出；如果有，它会打破常规的拓扑排序，通过Pre_processing通道提前唤醒这些消息节点
    """
    async def _handle_message_node_dependencies(
        self,
        node: SparkFlowEngineNode,
        span_context: Span,
    ) -> None:
        # 如果当前节点是开始节点，或子循环开始节点，则属于控制型节点，不产生业务输出，则不需要处理
        node_type = node.node_id.split("::")[0]
        if node_type in [NodeType.START.value, NodeType.ITERATION_START.value]:
            return

        # Check message or end node dependencies
        for msg_node_id, dep in self.engine_ctx.msg_or_end_node_deps.items():
            # 查看当前节点到消息节点的路径是否可达
            data_dep_path_info = (
                dep.data_dep_path_info.get(node.node_id, False)
                if hasattr(dep, "data_dep_path_info")
                else True
            )
            # 判断当前节点是消息节点的依赖节点、且消息节点的pre_processing没有被设置过、且数据依赖链路上没有被标记为不活跃
            should_execute_message_node = (
                node.node_id in dep.data_dep
                and not self.engine_ctx.node_run_status[
                    msg_node_id
                ].pre_processing.is_set()
                and data_dep_path_info
            )
            # 如果是则提前唤醒消息节点
            if should_execute_message_node:
                self.engine_ctx.node_run_status[msg_node_id].pre_processing.set()

                # 创建消息节点的异步执行任务，加入到DFS任务列表中
                task = asyncio.create_task(
                    self._execute_message_node(msg_node_id, span_context)
                )
                self.engine_ctx.dfs_tasks.append(task)

    """
    执行消息节点
    """
    async def _execute_message_node(
        self,
        msg_node_id: str,
        span_context: Span,
    ) -> NodeRunResult:
        """
        Execute a message node.

        :param msg_node_id: The ID of the message node to execute
        :param span_context: Tracing span for observability
        :return: NodeRunResult containing the execution result
        """
        try:
            node = self.engine_ctx.built_nodes[msg_node_id]
            # 策略模式，
            strategy = self.strategy_manager.get_strategy(node.node_id.split("::")[0])
            return await strategy.execute_node(node, self.engine_ctx, span_context)
        finally:
            self.engine_ctx.node_run_status[msg_node_id].complete.set()

    """
    设定current_node_id 到 node_ids分支的所有链路为”不活跃“
    """
    async def _deactivate_node_paths(
        self, current_node_id: str, node_ids: list, span: Span
    ) -> None:
        with span.start("deactivate_branch_paths") as span_context:
            for node_id in node_ids:
                # 获取包含该子分支的所有链路
                node_chains = self.engine_ctx.chains.get_branch_chains(
                    current_node_id, node_id
                )
                # 判定该链路为“不活跃”
                for simple_path in node_chains:
                    if not simple_path.inactive.is_set():
                        simple_path.inactive.set()
                        span_context.add_info_events(
                            {"inactive": simple_path.node_id_list}
                        )

    """
    递归地处理所有not_run节点: 处理所有not_run节点, 如果not_run节点所在的所有链路的incative为True, 则设置其下游节点为not_run状态
    """
    async def _set_nodes_logical_run_status(
        self, not_run_node_ids: List[str], span: Span
    ) -> None:
        """
        Set logical run status for nodes that should not run.
        """
        for not_run_node_id in not_run_node_ids:
            # 找到not_run_node_id所在的所有链路
            chains_of_node = self.engine_ctx.chains.get_node_chains(
                not_run_node_id
            ) or self.engine_ctx.chains.get_node_chains_with_node_id(not_run_node_id)

            # 检查包含当前节点的链路中，是否存在“活跃”的链路
            node_should_not_run = True
            for chain in chains_of_node:
                if not chain.inactive.is_set():
                    node_should_not_run = False
                    break

            # 包含该节点的链路中，如果没有任何链路活跃，则处理掉该节点相关的所有节点状态
            if node_should_not_run:
                # Set node status
                node_status = self.engine_ctx.node_run_status[not_run_node_id]
                node_status.not_run.set() # 标记为不运行
                node_status.processing.set() # 伪装触发“处理中”信号
                node_status.complete.set() # 立即标记为“完成”
                node_status.start_with_thread.set() # 解放等待该节点的线程

                # 记录日志
                if span:
                    span.add_info_events({"not_run_node_id": not_run_node_id})

                # 递归地处理所有下游节点
                if not self._is_terminal_node(not_run_node_id):
                    try:
                        next_node_ids = self.engine_ctx.chains.edge_dict[
                            not_run_node_id
                        ]
                        await self._set_nodes_logical_run_status(next_node_ids, span)
                    except Exception as e:
                        raise e

    def _is_terminal_node(self, node_id: str) -> bool:
        """
        Check if the node is a terminal node.

        :param node_id: The ID of the node to check
        :return: True if the node is a terminal node, False otherwise
        """
        return node_id.startswith(NodeType.END.value) or node_id.startswith(
            NodeType.ITERATION_END.value
        )

    """
    等待当前节点的所有链路的前继节点执行完成，或者链路标记为不活跃 
    """
    async def _wait_predecessor_nodes(
        self,
        node: SparkFlowEngineNode,
    ) -> None:
        """
        Wait for predecessor nodes to complete.

        :param node: The node to wait for predecessors
        :return: None
        """
        # 如果当前节点是起始节点 或者 子循环的起始节点，不需要等待前置节点
        node_type = node.id.split(":")[0]
        if node_type in [NodeType.START.value, NodeType.ITERATION_START.value]:
            return

        # 获取当前节点所属的所有链路
        node_chains = self.engine_ctx.chains.get_node_chains(node.node_id)
        # 为每条链路创建等待任务，等待前置节点完成
        tasks = []

        """
        遍历所有链路，创建tasks等待当前链路的前继节点执行完成 或者 当前链路标记为不活跃
        """
        for simple_path in node_chains:
            # 如果当前链路标记为不活跃，则掉过等待
            if simple_path.inactive.is_set():
                continue
            for i in range(len(simple_path.node_id_list) - 1):
                pre_node_id, current_node_id = (
                    simple_path.node_id_list[i],
                    simple_path.node_id_list[i + 1],
                )

                if current_node_id == node.node_id:
                    tasks.extend(
                        self._create_predecessor_wait_tasks(
                            node, pre_node_id, simple_path
                        )
                    )
        # 屏障同步，await 挂起当前的执行协程，知道tasks列表中所有Task对象都进入FINISHED状态
        if tasks:
            await asyncio.wait(tasks)

    """
    等待至少一个任务执行完成，就返回，其他任务取消
    """
    async def _wait_at_least_one_task_completed(self, tasks: list[Task]) -> None:
        """
        Wait for at least one task to complete and cancel all pending tasks.

        :param tasks: List of asyncio tasks to wait for
        :return: None
        """
        # 将tasks 全部记录到引擎的全局任务表中
        self.engine_ctx.dfs_tasks.extend(tasks)
        # 异步等待，当有一个任务执行完成就返回
        _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        await self._cancel_pending_task(pending)

    """
    等待前继节点完成 或者 当前链路标记为不活跃，返回List[Task]
    """
    def _create_predecessor_wait_tasks(
        self,
        node: SparkFlowEngineNode,
        pre_node_id: str,
        simple_path: SimplePath,
    ) -> List[Task]:
        """
        Create waiting tasks for predecessor nodes.

        :param node: The current node
        :param pre_node_id: The ID of the predecessor node
        :param simple_path: The simple path containing the nodes
        :return: List of asyncio tasks for waiting
        """
        tasks = []
        # 获得当前节点的所有前继节点
        pre_nodes = node.get_pre_nodes()

        for pre_node in pre_nodes:
            if pre_node.node_id == pre_node_id:
                """
                asyncio.create_task创建一个异步执行的Task对象，Task任务会在事件循环中异步运行，而不是向await一样一直等待
                任务目的: 等待当前链路的前继节点执行完成 或者 当前链路标记为不活跃
                Task对象中包含当前任务的执行状态、执行结果、异常信息等，可以通过Task对象来管理和控制异步任务的执行
                """
                wait_task = asyncio.create_task(
                    self._wait_at_least_one_task_completed(
                        [
                            asyncio.create_task(
                                self.engine_ctx.node_run_status[
                                    pre_node.node_id
                                ].complete.wait()
                            ),
                            asyncio.create_task(simple_path.inactive.wait()),
                        ]
                    )
                )
                tasks.append(wait_task)
        # 将tasks全部记录到引擎的全局任务表中，方便后续统一管理和取消
        self.engine_ctx.dfs_tasks.extend(tasks)
        return tasks

    def dumps(self, span: Span) -> bytes:
        """
        Serialize the engine to bytes.

        :param span: Tracing span for observability
        :return: Serialized engine as bytes
        """

        try:
            content = pickle.dumps(self)
            return content
        except Exception as e:
            # External exception caught, do not return to user
            span.record_exception(e)
            return b""

    @staticmethod
    def loads(
        build_result: bytes, span: Span
    ) -> Tuple[Optional["WorkflowEngine"], int]:
        """
        Deserialize engine from bytes.

        :param build_result: Byte object generated by pickle.dumps
        :param span: Tracing span for observability
        :return: Tuple of (engine instance, build timestamp)
        """
        try:
            engine_cache_entity: WorkflowEngine = pickle.loads(build_result)
            return engine_cache_entity, engine_cache_entity.engine_ctx.build_timestamp
        except Exception as e:
            # External exception caught, do not return to user
            span.record_exception(e)
            return None, 0


class WorkflowEngineFactory:
    """
    Factory for creating workflow engines.

    Provides static methods to create workflow engines and debug nodes
    from workflow DSL definitions.
    """

    """
    调用WorkflowEngineBuilder,构建完整的WorkflowEngine实例
    """
    @staticmethod
    def create_engine(
        sparkflow_dsl: WorkflowDSL,
        span: Span,
    ) -> WorkflowEngine:
        """
        Create a workflow engine.

        :param sparkflow_dsl: Workflow DSL definition
        :param span: Tracing span for observability
        :return: WorkflowEngine instance
        """
        with span.start() as span_context:
            builder = (
                WorkflowEngineBuilder(sparkflow_dsl)
                .build_chains() # DSL的逻辑线路
                .build_nodes(span_context) # 实例化Node
                .build_node_dependencies() # 构建Node之间的依赖关系
                .build_node_status() # 初始化状态机，每个节点准备好asyncio.Event对象记录执行状态
                .build_message_dependencies() # 挂载旁路消息，保证消息节点在数据依赖满足时被触发执行
            )

            return builder.build()


    """
    快速提取单个调试节点的工厂方法，主要用于调试某个节点执行是否正确
    """
    @staticmethod
    def create_debug_node(
        sparkflow_dsl: WorkflowDSL,
        span: Span,
    ) -> BaseNode:
        """
        Create a debug node.

        :param sparkflow_dsl: Workflow DSL definition
        :param span: Tracing span for observability
        :return: BaseNode instance for debugging
        """
        with span.start() as span_context:
            builder = WorkflowEngineBuilder(sparkflow_dsl).build_nodes(span_context)
            if len(sparkflow_dsl.nodes) == 0:
                raise ValueError("WorkflowDSL must have at least one node.")
            builder.start_node_id = sparkflow_dsl.nodes[0].id
            builder.chains = Chains(workflow_schema=sparkflow_dsl)
            engine = builder.build()
            if (
                engine.engine_ctx
                and builder.start_node_id in engine.engine_ctx.built_nodes
            ):
                return engine.engine_ctx.built_nodes[
                    builder.start_node_id
                ].node_instance
            else:
                raise ValueError(f"Start node ({builder.start_node_id}) not found.")


class WorkflowEngineBuilder:
    """
    Builder for constructing workflow engines.

    Implements the Builder pattern to construct workflow engines step by step,
    including building chains, nodes, dependencies, and execution status.
    """

    chains: Chains

    def __init__(self, sparkflow_dsl: WorkflowDSL):
        self.sparkflow_dsl: WorkflowDSL = sparkflow_dsl # DSL json格式
        self.built_nodes: Dict[str, SparkFlowEngineNode] = {} # 节点池
        self.start_node_id: str = "" # 入口标志: 入口节点ID
        self.variable_pool = VariablePool(sparkflow_dsl.nodes) # 变量池
        self.iteration_engine_nodes: Dict[str, str] = {} # 迭代节点间的映射关系
        self.iteration_engine: Dict[str, WorkflowEngine] = {} # 子引擎集合，key为迭代开始节点ID，value为对应的子引擎，(如果工作流内部包含循环，该循环本质上视作：一个独立的子引擎工作流)
        self.end_node_output_mode = EndNodeOutputModeEnum.VARIABLE_MODE # 输出模式
        self.node_max_token: Dict[str, int] = {} # 每个节点的最大Token预算表
        self.msg_or_end_node_deps: Dict[str, MsgOrEndDepInfo] = {} # 节点依赖图，记录每个节点依赖哪些前置节点的输出。
        self.node_run_status: Dict[str, NodeRunningStatus] = {} # 每个节点的运行状态

    """
    最终调用WorkflowEngine的工厂方法，构建实例
    """
    def build(self) -> WorkflowEngine:
        """
        Build the workflow engine.

        :return: Complete WorkflowEngine instance
        """
        support_stream_node_ids = set()
        # 通过节点ID判断哪些节点的内容需要以SSE的方式实时推送到前端
        for node_id in self.built_nodes:
            if node_id.split("::")[0] in [
                NodeType.END.value,
                NodeType.MESSAGE.value,
            ]:
                support_stream_node_ids.add(node_id)

        # 将主引擎的变量池、节点状态、执行链等打包成WorkflowEngineCtx,传给子引擎，保证子引擎能够访问和修改主引擎的上下文信息，实现主子引擎之间的协同工作
        for _, iteration_engine in self.iteration_engine.items():
            iteration_engine.engine_ctx = WorkflowEngineCtx(
                variable_pool=self.variable_pool,
                iteration_engine=self.iteration_engine,
                msg_or_end_node_deps=self.msg_or_end_node_deps,
                node_run_status=self.node_run_status,
                built_nodes=self.built_nodes,
                chains=self.chains,
            )

        # 创建WorkflowEngine实例
        return WorkflowEngine(
            engine_ctx=WorkflowEngineCtx(
                variable_pool=self.variable_pool,
                iteration_engine=self.iteration_engine,
                msg_or_end_node_deps=self.msg_or_end_node_deps,
                node_run_status=self.node_run_status,
                built_nodes=self.built_nodes,
                chains=self.chains,
            ),
            sparkflow_engine_node=self.built_nodes[self.start_node_id],
            support_stream_node_ids=support_stream_node_ids,
            node_max_token=self.node_max_token,
            workflow_dsl=self.sparkflow_dsl,
            end_node_output_mode=self.end_node_output_mode,
        )

    def build_nodes(self, span_context: Span) -> "WorkflowEngineBuilder":
        """
        Build SparkFlow nodes.

        :param span_context: Tracing span for observability
        :return: Self for method chaining
        """
        for node in self.sparkflow_dsl.nodes:

            # 创建对应的执行节点
            spark_node_instance = self._create_engine_node(
                node_id=node.id, span_context=span_context
            )

            # 确定执行节点类型
            self._handle_special_node_types(node, spark_node_instance)

            # 查询是否已经创建节点
            if node.id in self.built_nodes:
                raise CustomException(
                    CodeEnum.ENG_BUILD_ERROR,
                    err_msg=f"Node: {node.id} duplicate build",
                )
            # 没有则存入nodes字典
            self.built_nodes[node.id] = spark_node_instance

        # 为每个循环节点定制一个子引擎，并将循环开始节点ID与子引擎进行绑定，存入iteration_engine字典中，方便后续构建迭代链和执行迭代节点时使用
        self._build_iteration_engines()

        return self

    def build_chains(self) -> "WorkflowEngineBuilder":
        """
        Build execution chains.

        :return: Self for method chaining
        """
        self.chains = Chains(workflow_schema=self.sparkflow_dsl)
        self.chains.gen()
        return self

    def build_node_dependencies(self) -> "WorkflowEngineBuilder":
        """
        Build node dependencies.

        :return: Self for method chaining
        """
        for edge in self.sparkflow_dsl.edges:
            self._build_single_edge_dependency(edge)
        return self

    def build_message_dependencies(self) -> "WorkflowEngineBuilder":
        """
        Build message dependencies.

        :return: Self for method chaining
        """
        msg_or_end_node_deps_list = []

        # Get main chain message dependencies
        for chain in self.chains.master_chains:
            msg_or_end_node_dep: Dict[str, MsgOrEndDepInfo] = {}
            for node_id in reversed(chain.node_id_list):
                self._build_node_message_dependency(node_id, msg_or_end_node_dep)
            msg_or_end_node_deps_list.append(msg_or_end_node_dep)

        # Handle iteration chain message dependencies
        for iteration_chain in self.chains.iteration_chains.values():
            for chain in iteration_chain.master_chains:
                msg_or_end_node_dep_iter: Dict[str, MsgOrEndDepInfo] = {}
                for node_id in reversed(chain.node_id_list):
                    self._build_node_message_dependency(
                        node_id, msg_or_end_node_dep_iter
                    )
                msg_or_end_node_deps_list.append(msg_or_end_node_dep_iter)

        # Merge message dependencies
        self._merge_message_dependencies(msg_or_end_node_deps_list)

        # Build data dependencies
        self._build_data_dependencies()

        return self

    def build_node_status(self) -> "WorkflowEngineBuilder":
        """
        Build node running status.

        :return: Self for method chaining
        """
        for node in self.sparkflow_dsl.nodes:
            if node.id:
                self.node_run_status[node.id] = NodeRunningStatus()
        return self

    def _validate_node(self, node_id: str, node: Node) -> None:
        from workflow.engine.nodes.cache_node import tool_classes

        # 判断节点类型是否合法
        node_type = node_id.split(":")[0]
        node_class = tool_classes.get(node_type)

        if not node_class:
            raise CustomException(
                CodeEnum.ENG_NODE_PROTOCOL_VALIDATE_ERROR,
                err_msg=f"Current workflow does not support node type: {node_type}",
            )

    def _create_engine_node(
        self, node_id: str, span_context: Span
    ) -> SparkFlowEngineNode:
        """
        Create an engine node.

        :param node_id: The ID of the node to create
        :param span_context: Tracing span for observability
        :return: SparkFlowEngineNode instance
        """
        node = self.sparkflow_dsl.check_nodes_exist(node_id)
        # Validate node configuration
        self._validate_node(node_id, node)
        return NodeFactory.create(node, span_context)

    """
    为循环节点定制子引擎，子引擎ID为循环开始节点ID
    """
    def _build_iteration_engines(self) -> None:
        """
        Build iteration engines for iteration nodes.

        :return: None
        :raises CustomException: If iteration start node is not found
        """
        for (
            iteration_start_node_id,
            _,
        ) in self.iteration_engine_nodes.items():
            # 检查循环节点是否在节点池中
            if iteration_start_node_id not in self.built_nodes:
                raise CustomException(
                    CodeEnum.ENG_BUILD_ERROR,
                    err_msg=f"Iteration start node: {iteration_start_node_id} does not exist",
                    cause_error=f"Iteration start node: {iteration_start_node_id} does not exist",
                )
            # 创建子引擎
            self.iteration_engine[iteration_start_node_id] = WorkflowEngine(
                sparkflow_engine_node=self.built_nodes[iteration_start_node_id],
                workflow_dsl=self.sparkflow_dsl,
            )

    def _handle_special_node_types(
        self, node: Node, spark_node_instance: SparkFlowEngineNode
    ) -> None:
        """
        Handle special node types.

        :param node: The node instance
        :param spark_node_instance: The SparkFlow engine node instance
        :return: None
        """
        node_type = node.get_node_type()
        # 开始节点
        if node_type == NodeType.START.value:
            self.start_node_id = node.id
        # 意图决策节点
        elif node_type == NodeType.DECISION_MAKING.value:
            self._handle_decision_making_node(node.id, node)
        # LLM节点
        elif node_type == NodeType.LLM.value:
            self._handle_llm_node(node.id, node)
        # 迭代节点
        elif node_type == NodeType.ITERATION.value:
            self._handle_iteration_node(node.id, node)
        # 结束节点
        elif node_type == NodeType.END.value:
            self._handle_end_node(spark_node_instance)

    def _handle_decision_making_node(self, node_id: str, node: Node) -> None:
        """
        Handle decision making node.

        :param node_id: The ID of the decision making node
        :param node: The node instance
        :return: None
        :raises CustomException: If intent chains are missing
        """
        classes = node.data.nodeParam.get("intentChains")
        if not classes:
            raise CustomException(
                CodeEnum.ENG_NODE_PROTOCOL_VALIDATE_ERROR,
                err_msg=f"Decision node: {node_id} intent does not exist",
                cause_error=f"Decision node: {node_id} intent does not exist",
            )

        self.node_max_token[node_id] = int(node.data.nodeParam.get("maxTokens", "0"))

    def _handle_llm_node(self, node_id: str, node: Node) -> None:
        """
        Handle LLM node.

        :param node_id: The ID of the LLM node
        :param node: The node instance
        :return: None
        """
        self.node_max_token[node_id] = int(node.data.nodeParam.get("maxTokens", "0"))

    def _handle_iteration_node(self, node_id: str, node: Node) -> None:
        """
        Handle iteration node.

        :param node_id: The ID of the iteration node
        :param node: The node instance
        :return: None
        :raises CustomException: If iteration start node ID is missing
        """
        iteration_start_node_id = node.data.nodeParam.get("IterationStartNodeId", "")
        if not iteration_start_node_id:
            raise CustomException(
                CodeEnum.ENG_NODE_PROTOCOL_VALIDATE_ERROR,
                err_msg=f"Iteration node: {node.id} iteration start node does not exist",
            )
        self.iteration_engine_nodes[iteration_start_node_id] = node_id

    def _handle_end_node(self, spark_node_instance: SparkFlowEngineNode) -> None:
        """
        Handle end node.

        :param spark_node_instance: The SparkFlow engine node instance
        :return: None
        """
        output_mode = (
            spark_node_instance.node_instance.outputMode
            if hasattr(spark_node_instance.node_instance, "outputMode")
            else 0
        )
        if output_mode == 0:
            self.end_node_output_mode = EndNodeOutputModeEnum.VARIABLE_MODE
        else:
            self.end_node_output_mode = EndNodeOutputModeEnum.PROMPT_MODE

    def _build_single_edge_dependency(self, edge: Edge) -> None:
        """
        Build dependency for a single edge.

        :param edge: Edge dictionary containing source and target node information
        :return: None
        :raises CustomException: If source or target node is not found
        """
        source_node_id = edge.sourceNodeId
        source_handle = edge.sourceHandle
        target_node_id = edge.targetNodeId

        source_node = self.built_nodes.get(source_node_id)
        target_node = self.built_nodes.get(target_node_id)

        if not source_node:
            raise CustomException(
                CodeEnum.ENG_BUILD_ERROR,
                err_msg=f"Node not found {source_node_id}",
                cause_error=f"Node not found {source_node_id}",
            )

        if not target_node:
            raise CustomException(
                CodeEnum.ENG_BUILD_ERROR,
                err_msg=f"Node not found {target_node_id}",
                cause_error=f"Node not found {target_node_id}",
            )

        # Handle source handle
        if source_handle and source_handle.startswith("intent_chain|"):
            source_handle = source_handle.split("|")[1]

        # Build dependency relationship based on handle type
        if "fail_one_of" in source_handle:
            source_node.add_fail_node(target_node)
            target_node.add_pre_node(source_node)
        else:
            source_node.add_next_node(target_node)
            target_node.add_pre_node(source_node)
            if source_handle:
                source_node.add_classify_class(source_handle, target_node_id)

    def _build_data_dependencies(self) -> None:
        """
        Build data dependencies.

        :return: None
        """
        for node in self.sparkflow_dsl.nodes:
            if not (
                node.id.startswith(NodeType.MESSAGE.value)
                or node.id.startswith(NodeType.END.value)
            ):
                continue

            inputs = node.data.inputs
            for input_item in inputs:
                var_type = input_item.input_schema.value.type
                if var_type == ValueType.LITERAL.value:
                    continue

                content = input_item.input_schema.value.content
                if isinstance(content, NodeRef):
                    ref_node_id = content.nodeId

                if ref_node_id:
                    self.msg_or_end_node_deps[node.id].data_dep.add(ref_node_id)

                    # Check if normal path exists
                    if self._has_normal_path(ref_node_id, node.id):
                        self.msg_or_end_node_deps[node.id].data_dep_path_info[
                            ref_node_id
                        ] = True

    def _has_normal_path(self, source: str, target: str) -> bool:
        """
        Check if there is a normal path (non-failure path) between source and target.

        :param source: Source node ID
        :param target: Target node ID
        :return: True if normal path exists, False otherwise
        """
        # Build graph
        graph: Dict[str, List[Dict[str, str]]] = {}
        for edge in self.sparkflow_dsl.edges:
            src = edge.sourceNodeId
            tgt = edge.targetNodeId
            if src not in graph:
                graph[src] = []
            graph[src].append({"target": tgt, "handle": edge.sourceHandle})

        visited = set()

        def dfs(node: str) -> bool:
            if node == target:
                return True

            visited.add(node)

            for edge in graph.get(node, []):
                next_node = edge["target"]
                if next_node in visited:
                    continue

                # Skip failure paths
                if edge.get("handle") and "fail_one_of" in edge.get("handle", ""):
                    continue

                if dfs(next_node):
                    return True

            visited.remove(node)
            return False

        return dfs(source)

    def _merge_message_dependencies(
        self, msg_or_end_node_deps_list: List[Dict]
    ) -> None:
        """
        Merge message dependencies.

        :param msg_or_end_node_deps_list: List of message or end node dependencies
        :return: None
        """
        for msg_or_end_node_dep in msg_or_end_node_deps_list:
            for node_id, node_dep_info in msg_or_end_node_dep.items():
                if node_id not in self.msg_or_end_node_deps:
                    self.msg_or_end_node_deps[node_id] = node_dep_info
                else:
                    self.msg_or_end_node_deps[node_id].node_dep.update(
                        node_dep_info.node_dep
                    )

    def _build_node_message_dependency(
        self, node_id: str, msg_or_end_node_dep: Dict
    ) -> None:
        """
        Build message dependency for a single node.

        :param node_id: The ID of the node
        :param msg_or_end_node_dep: Dictionary to store message dependencies
        :return: None
        """
        node_fail_branch = self._check_node_fail_branch(node_id)

        if self._should_build_message_dependency(node_id, node_fail_branch):
            # Handle special logic for iteration nodes
            if node_id.split("::")[0] == NodeType.ITERATION.value:
                if not self._iteration_chain_has_message(node_id):
                    return

            # Add current node to existing message dependencies
            for existing_dep in msg_or_end_node_dep.values():
                existing_dep.node_dep.add(node_id)

            # Create new dependency information for current node
            msg_or_end_node_dep[node_id] = MsgOrEndDepInfo(
                node_dep=set(), data_dep=set(), data_dep_path_info={}
            )

    def _check_node_fail_branch(self, node_id: str) -> bool:
        """
        Check if node has failure branch.

        :param node_id: The ID of the node to check
        :return: True if node has failure branch, False otherwise
        """
        for node in self.sparkflow_dsl.nodes:
            if node.id == node_id:
                retry_config = node.data.retryConfig
                return (
                    retry_config.should_retry
                    and retry_config.error_strategy == ErrorHandler.FailBranch.value
                )
        return False

    def _iteration_chain_has_message(self, node_id: str) -> bool:
        """
        Check if iteration chain contains message nodes.

        :param node_id: The ID of the iteration node
        :return: True if iteration chain has message nodes, False otherwise
        """
        iteration_chain = self.chains.iteration_chains[node_id]
        for master_chain in iteration_chain.master_chains:
            for iteration_node_id in master_chain.node_id_list:
                if iteration_node_id.startswith(NodeType.MESSAGE.value):
                    return True
        return False

    def _should_build_message_dependency(
        self, node_id: str, node_fail_branch: bool
    ) -> bool:
        """
        Determine whether message dependency should be built.

        :param node_id: The ID of the node
        :param node_fail_branch: Whether the node has failure branch
        :return: True if message dependency should be built, False otherwise
        """
        node_type_prefixes = [
            NodeType.MESSAGE.value,
            NodeType.END.value,
            NodeType.IF_ELSE.value,
            NodeType.DECISION_MAKING.value,
            NodeType.QUESTION_ANSWER.value,
        ]

        return (
            any(node_id.startswith(prefix) for prefix in node_type_prefixes)
            or node_id.split("::")[0] == NodeType.ITERATION.value
            or node_fail_branch
        )
