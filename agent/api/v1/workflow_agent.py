"""Workflow Agent API endpoints."""

from typing import Annotated, Any, AsyncGenerator, cast

from fastapi import APIRouter, Header
from pydantic import ConfigDict
from starlette.responses import StreamingResponse

from api.schemas.completion_chunk import ReasonChatCompletionChunk
from api.schemas.workflow_agent_inputs import CustomCompletionInputs
from api.v1.base_api import CompletionBase
from common_imports import Span
from engine.workflow_agent_runner import WorkflowAgentRunner
from service.builder.workflow_agent_builder import WorkflowAgentRunnerBuilder

workflow_agent_router = APIRouter(prefix="/agent/v1")

headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class CustomChatCompletion(CompletionBase):
    """Custom chat completion for workflow agents."""

    bot_id: str
    uid: str
    question: str
    model_config = ConfigDict(arbitrary_types_allowed=True)
    span: Span

    def __init__(self, inputs: CustomCompletionInputs, **data: Any) -> None:
        super().__init__(inputs=inputs, **data)

    async def build_runner(self, span: Span) -> WorkflowAgentRunner:
        """Build WorkflowAgentRunner"""
        builder = WorkflowAgentRunnerBuilder(
            app_id=self.app_id,
            uid=self.uid,
            span=span,
            inputs=cast(CustomCompletionInputs, self.inputs),
        )
        # 等待builder构建完成并返回，不是返回一个 “协程对象”
        return await builder.build()

    async def do_complete(self) -> AsyncGenerator[str, None]:
        """Run agent"""
        # 调用span.start创建一个名为"WorkflowAgentNode"的子span,
        with self.span.start("WorkflowAgentNode") as sp:
            # 将当前请求的关键标识符绑定到这个监控片段上
            sp.set_attributes(
                attributes={
                    "app_id": self.app_id,
                    "bot_id": self.bot_id,
                    "uid": self.uid,
                }
            )
            # 标记当前片段的信息，bot_id作为服务标识，caller和log_caller用于区分调用来源和日志记录来源，
            node_trace = await self.build_node_trace(bot_id=self.bot_id, span=sp)
            # 统计Token消耗、API调用或运行成本
            meter = await self.build_meter(sp)

            # Use parent class run_runner method which includes _finalize_run logic
            async for response in self.run_runner(node_trace, meter, span=sp):
                yield response


"""
FastAPI 标准的路由装饰器，

"""


@workflow_agent_router.post(  # type: ignore[misc]
    "/custom/chat/completions",
    description="Agent execution - user mode",
    response_model=None,  # 不对输出响应进行自动的Pydantic模型验证，因为是流式传输，是一个不断输出的”管道“对象
)
async def custom_chat_completions(
        x_consumer_username: Annotated[str, Header()],
        completion_inputs: CustomCompletionInputs,
) -> StreamingResponse:
    """Agent execution - user mode

    Args:
        completion_inputs: Request body
        app_id: Application ID
        bot_id: Bot ID
        uid: User ID
        span: Trace object

    Returns:
        Streaming response
    """
    # Span 是 OTLP链路追踪的核心工具，接收 app_id 和 uid 作为标识，系统后台会生成一个唯一的Trace ID，辅助追踪和分析整个请求的生命周期
    span = Span(app_id=x_consumer_username, uid=completion_inputs.uid)
    completion = CustomChatCompletion(
        app_id=x_consumer_username,
        inputs=completion_inputs,
        log_caller=completion_inputs.meta_data.caller,
        span=span,
        bot_id="",
        uid=completion_inputs.uid,
        question=completion_inputs.get_last_message_content(),  # 捕获输入的最后一句话
    )

    async def generate() -> AsyncGenerator[str, None]:
        """Generator for streaming response."""
        async for response in completion.do_complete():
            # yield，每生成一个数据块时，就将其发送到客户端，同时函数不结束，继续等待下一次数据产生。
            yield response

    return StreamingResponse(
        generate(),
        # media_type="text/event-stream",  # 服务器发送事件（SSE），适用于需要保持连接并持续发送数据的场景，客户端可以实时接收和处理数据流
        media_type="application/json",  # 逐行json，每一行是一个独立的JSON对象，客户端可以逐行解析处理
        headers=headers,  # 添加HTTP头，告诉请求端不缓存响应，以确保数据能够实时传输到客户端
    )
