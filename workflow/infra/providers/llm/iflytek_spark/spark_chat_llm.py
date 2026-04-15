"""
Main implementation of iFlytek Spark Chat LLM provider.

This module provides the core functionality for interacting with iFlytek's Spark Chat API,
including WebSocket connection management, message handling, and streaming responses.
"""

import asyncio
import json
import os
import time
from typing import Any, AsyncIterator, Dict, Tuple

import websockets
from tenacity import retry, retry_if_exception_type, stop_after_attempt

from workflow.engine.nodes.entities.llm_response import LLMResponse
from workflow.exception.e import CustomException
from workflow.exception.errors.err_code import CodeEnum
from workflow.extensions.otlp.log_trace.node_log import NodeLog
from workflow.extensions.otlp.trace.span import Span
from workflow.infra.providers.llm.chat_ai import ChatAI
from workflow.infra.providers.llm.iflytek_spark.const import RETRY_CNT
from workflow.infra.providers.llm.iflytek_spark.spark_chat_auth import SparkChatHmacAuth

"""
@retry装饰器设置：当网络连接被掐断时，自动重试链接，最大重试次数由RETRY_CNT定义
等待响应信息
"""
@retry(
    stop=stop_after_attempt(RETRY_CNT),  # Maximum retry attempts
    retry=retry_if_exception_type(
        websockets.ConnectionClosed
    ),  # Retry only on connection closed
)
async def recv_with_retry(ws_handle: websockets.WebSocketClientProtocol) -> str | bytes:
    """
    Receive message from WebSocket with retry mechanism.

    :param ws_handle: WebSocket client protocol handle
    :return: Received message data
    """
    return await ws_handle.recv()

"""
SparkAPI 使用WebSocket协议进行双向流式通信
"""
class SparkChatAi(ChatAI):
    """
    iFlytek Spark Chat AI implementation.

    This class provides the main interface for interacting with iFlytek's Spark Chat API,
    handling WebSocket connections, message streaming, and response processing.
    """
    # 指定星火版本
    spark_version: str
    # 补丁ID列表，用于加载特定微调模型或适配器
    patch_id: list = []
    # 允许任意类型的字段，且不保护任何命名空间，以支持灵活的数据结构和字段命名
    model_config = {"arbitrary_types_allowed": True, "protected_namespaces": ()}

    def token_calculation(self, text: str) -> int:
        """
        Calculate the number of tokens in the given text.

        :param text: Input text to calculate tokens for
        :return: Number of tokens
        """
        raise NotImplementedError

    def image_processing(self, image_path: str) -> Any:
        """
        Process image data.

        :param image_path: Path to the image file
        :return: Processed image result
        """
        raise NotImplementedError

    """
    构造带鉴权的WebSocket URL
    """
    def assemble_url(self, span: Span) -> str:
        """
        Assemble the authenticated URL for Spark Chat API.

        :param span: Tracing span for logging
        :return: Authenticated WebSocket URL
        """
        url_auth = SparkChatHmacAuth(self.model_url, self.api_key, self.api_secret)
        span.add_info_events({"spark_url": self.model_url})
        url = url_auth.create_url()
        return url

    """
    构建请求的JSON载荷，包括消息内容和参数配置
    """
    def assemble_payload(self, message: list, **kwargs: Any) -> str:
        """
        Assemble the payload for Spark Chat API request.

        :param message: List of conversation messages
        :param kwargs: Additional parameters including search_disable flag
        :return: JSON string payload for the API request
        """
        search_disable = kwargs.get("search_disable", True)
        chat = {
            "domain": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_k": self.top_k,
            "auditing": "default",
        }
        if not search_disable:
            chat.update(
                {
                    "tools": [
                        {
                            "type": "web_search",
                            "web_search": {
                                "enable": True,
                                "show_ref_label": False,
                                "search_mode": "normal",
                            },
                        }
                    ]
                }
            )
        else:
            chat.update({"question_type": "not_knowledge"})
        header: Dict[str, Any] = {
            "app_id": self.app_id,
            "uid": self.uid,
        }
        if self.patch_id:
            header["patch_id"] = self.patch_id

        payload_data = {
            "header": header,
            "parameter": {"chat": chat},
            "payload": {"message": {"text": message}},
        }
        return json.dumps(payload_data, ensure_ascii=False)
    """
    解析Spark-API返回的每一帧原始消息
    输入：LLM的响应信息
    输出：错误码，响应状态，响应内容，推理内容，token使用情况
    """
    def decode_message(self, msg: dict) -> Tuple[int, int, str, str, Dict[str, Any]]:
        """
        Decode and extract information from Spark API response message.

        :param msg: Raw message dictionary from Spark API
        :return: Tuple containing (code, status, content, reasoning_content, token_usage)
        """
        # 错误码，0为正常响应
        code = msg["header"]["code"]
        # 响应状态，0：正常响应；1：响应中；2：响应完成
        status = msg["header"]["status"]
        # 响应载荷（响应体）
        resp_payload = msg["payload"]
        text = resp_payload.get("choices", {}).get("text", [{}])[0]
        # 响应内容
        content = text.get("content", "")
        # 推理内容
        reasoning_content = text.get("reasoning_content", "")
        # 消耗token数量
        token_usage = resp_payload.get("usage", {}).get("text", {})
        return code, status, content, reasoning_content, token_usage

    """
    异步消息接收生成器，持续监听WebSocket连接并处理接收到的消息，同时支持超时控制和异常处理
    
    """
    async def _recv_messages(
        self,
        ws_handle: websockets.WebSocketClientProtocol,
        timeout: float | None = None,
    ) -> AsyncIterator[Any]:
        """
        Receive messages from WebSocket connection with timeout handling.

        :param ws_handle: WebSocket client protocol handle
        :param timeout: Optional timeout in seconds for message reception
        :return: Async iterator yielding received messages
        """
        while True:
            try:
                # 等待响应信息
                if timeout is not None:
                    msg_json = await asyncio.wait_for(
                        recv_with_retry(ws_handle), timeout=timeout
                    )
                else:
                    msg_json = await recv_with_retry(ws_handle)
                yield msg_json
            # 超时报错
            except asyncio.TimeoutError as e:
                raise CustomException(
                    err_code=CodeEnum.SPARK_REQUEST_ERROR,
                    err_msg=f"LLM response timeout ({timeout}s)",
                    cause_error=f"LLM response timeout ({timeout}s)",
                ) from e
            except websockets.ConnectionClosed as err:
                # After RETRY_CNT retries, this will catch the final ConnectionClosed exception
                raise err
            except CustomException as err:
                raise err
            except Exception as err:
                raise CustomException(
                    err_code=CodeEnum.SPARK_REQUEST_ERROR,
                    err_msg=f"{str(err)}",
                    cause_error=f"{str(err)}",
                ) from err

    """
    主调度入口
    """
    async def achat(
        self,
        flow_id: str,
        user_message: list,
        span: Span,
        extra_params: dict = {},
        timeout: float | None = None,
        search_disable: bool = True,
        event_log_node_trace: NodeLog | None = None,
    ) -> AsyncIterator[LLMResponse]:
        """
        Asynchronously call the Spark Chat API.

        :param flow_id: Unique identifier for the workflow flow
        :param user_message: List of user messages for the conversation
        :param span: Tracing span for logging and monitoring
        :param extra_params: Additional parameters for the request
        :param timeout: Optional timeout for the request
        :param search_disable: Whether to disable web search functionality
        :param event_log_node_trace: Optional node trace logger
        :return: Async iterator yielding LLM response objects
        """
        # 生成鉴权URL
        url = self.assemble_url(span)
        # 生成连接成功后的请求载荷
        payload = self.assemble_payload(user_message, search_disable=search_disable)
        # 设置Spark LLM “思维链”模式，判断是否快速推理输出
        payload = await self._handle_quickly_think_req_body(
            flow_id=flow_id, body=payload
        )
        # 记录当前节点请求载荷的日志
        if event_log_node_trace:
            event_log_node_trace.append_config_data(json.loads(payload))
        span.add_info_events({"payload": payload})
        llm_first_token_cost: float = -1
        try:
            # 建立websocket连接
            async with websockets.connect(
                url,
                ping_interval=None,
                ping_timeout=None,
                timeout=60,
                close_timeout=1,
            ) as ws_handle:
                start_time = time.time()
                # 发送请求载荷
                await ws_handle.send(payload)
                # 异步处理响应信息
                async for msg_json in self._recv_messages(ws_handle, timeout):
                    msg = json.loads(msg_json)
                    # 记录首字耗时
                    if llm_first_token_cost == -1:
                        llm_first_token_cost = round(time.time() - start_time, 2)
                        span.add_info_events(
                            {"llm first token cost: ": llm_first_token_cost}
                        )
                        if event_log_node_trace:
                            event_log_node_trace.set_node_first_cost_time(
                                llm_first_token_cost
                            )
                    span.add_info_events({"recv": json.dumps(msg, ensure_ascii=False)})
                    if event_log_node_trace:
                        event_log_node_trace.add_info_log(
                            json.dumps(msg, ensure_ascii=False)
                        )
                    yield LLMResponse(msg=msg)
        # websocket连接关闭异常处理
        except websockets.ConnectionClosedError as conn_err:
            span.add_error_event(f"WebSocket connection error: {conn_err}")
            span.record_exception(conn_err)
            raise CustomException(
                err_code=CodeEnum.SPARK_REQUEST_ERROR,
                err_msg="WebSocket connection closed abnormally",
                cause_error=f"WebSocket connection closed abnormally, {conn_err}",
            ) from conn_err
        # websocket连接异常处理
        except websockets.WebSocketException as err:
            span.add_error_event(f"WebSocket exception: {err}")
            span.record_exception(err)
            raise CustomException(
                err_code=CodeEnum.SPARK_REQUEST_ERROR,
                err_msg="WebSocket connection exception",
                cause_error=f"WebSocket connection exception, {err}",
            )
        # 其他异常处理
        except Exception as e:
            span.record_exception(e)
            raise e
    """
    动态调整“思维链”模式
    根据QUICKLY_THINK设置，强制关闭模型的enable_thinking参数，实现快速推理输出
    """
    async def _handle_quickly_think_req_body(self, flow_id: str, body: str) -> str:
        """
        Handle quick thinking configuration for specific flows and models.

        :param flow_id: Unique identifier for the workflow flow
        :param body: Request body JSON string
        :return: Modified request body with thinking configuration
        """
        quickly_think_flow_ids = os.getenv("QUICKLY_THINK_FLOW_IDS", "").split(",")
        quickly_think_models = os.getenv("QUICKLY_THINK_MODELS", "").split(",")
        quickly_think_apps = os.getenv("QUICKLY_THINK_APPS", "").split(",")

        if flow_id in quickly_think_flow_ids or self.app_id in quickly_think_apps:
            if self.model_name not in quickly_think_models:
                return body
            body_dict = json.loads(body)
            body_dict["parameter"]["chat"]["enable_thinking"] = False
            return json.dumps(body_dict, ensure_ascii=False)
        return body
