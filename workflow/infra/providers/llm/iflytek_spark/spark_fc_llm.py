"""
Function calling implementation for iFlytek Spark LLM provider.

This module provides functionality for function calling with the Spark API,
allowing the LLM to invoke predefined functions based on user input.
"""

import json
from typing import Any, Dict, List, Optional

import websockets
from pydantic import BaseModel

from workflow.exception.e import CustomException
from workflow.exception.errors.code_convert import CodeConvert
from workflow.exception.errors.err_code import CodeEnum
from workflow.extensions.otlp.log_trace.node_log import NodeLog
from workflow.extensions.otlp.trace.span import Span
from workflow.infra.providers.llm.iflytek_spark.schemas import Function, SparkAiMessage
from workflow.infra.providers.llm.iflytek_spark.spark_chat_auth import SparkChatHmacAuth

"""
创建Spark Function Calling AI类
"""
class SparkFunctionCallAi(BaseModel):
    """
    iFlytek Spark Function Calling AI implementation.

    This class handles function calling interactions with the Spark API,
    allowing the LLM to invoke predefined functions based on user queries.
    """
    # url
    model_url: str
    # 模型名称
    model_name: str
    # 模型版本
    spark_version: str
    # 随机采样参数
    temperature: float
    # app_id\api_key\api_secret
    app_id: str
    api_key: str
    api_secret: str
    # 单轮会话最大token数
    max_tokens: int
    # 前k个最相关token中随机选择token
    top_k: int
    # 用户id
    uid: str
    # 微调补丁
    patch_id: List[str] = []
    question_type: str = ""
    function_choice: str = "extractor_parameter"

    model_config = {"arbitrary_types_allowed": True, "protected_namespaces": ()}

    """
    生成具备HMAC-SHA256 签名的 WebSocket 安全连接地址
    """
    def assemble_url(self, span: Span) -> str:
        """
        Assemble the authenticated URL for Spark Function Call API.

        :param span: Tracing span for logging
        :return: Authenticated WebSocket URL
        """
        span.add_info_events({"spark_url": self.model_url})
        url_auth = SparkChatHmacAuth(self.model_url, self.api_key, self.api_secret)
        url = url_auth.create_url()
        return url

    """
    将对话上下文、工具列表 打包成符合Spark Function Call API规范的JSON载荷
    输入：message:{history+role+user_input} function:{function_list}
    连接讯飞的WebSocket请求体规范，{ "header": { ...鉴权和对话信息 }, "parameter": { ...模型配置参数 }, "payload": { ...对话内容和工具列表 }}
    """
    def assemble_payload(self, message: list, function: list) -> str:
        """
        Assemble the payload for Spark Function Call API request.

        :param message: List of conversation messages
        :param function: List of available functions for the LLM to call
        :return: JSON string payload for the API request
        """
        # 构建符合Spark API规范的请求载荷，包含对话上下文、函数列表和参数设置
        payload_data: Dict[str, Any] = {
            "header": {"app_id": self.app_id, "uid": self.uid},
            "parameter": {
                "chat": {
                    "domain": self.model_name,
                    "temperature": self.temperature,
                    "max_tokens": self.max_tokens,
                    "top_k": self.top_k,
                    "auditing": "default",
                }
            },
            "payload": {"message": {"text": message}, "functions": {"text": function}},
        }
        if self.patch_id:
            payload_data["header"]["patch_id"] = self.patch_id
        if self.question_type:
            payload_data["parameter"]["chat"]["question_type"] = self.question_type
        if self.function_choice:
            payload_data["parameter"]["chat"]["function_choice"] = self.function_choice
        return json.dumps(payload_data, ensure_ascii=False)

    """
    Websocket连接中，异步循环监听消息，直到捕获到完整的函数调用结果或连接关闭
    输出：获取function_call结果，包含function_name、token_usage、arguments信息
    """
    async def _recv_messages(
        self, ws_handle: websockets.WebSocketClientProtocol, span: Span
    ) -> tuple[str, dict, str]:
        """
        Receive and process function call messages from WebSocket.

        :param ws_handle: WebSocket client protocol handle
        :param span: Tracing span for logging
        :return: Tuple containing (function_name, token_usage, arguments)
        """
        while True:
            try:
                # 等待发送的数据帧，并将其解析为JSON格式的消息对象
                msg = json.loads(await ws_handle.recv())
                span.add_info_events(
                    {"function_call_recv": json.dumps(msg, ensure_ascii=False)}
                )
                # 响应状态码
                code = msg["header"]["code"]
                if code != 0:
                    raise CustomException(
                        err_code=CodeConvert.sparkCode(code),
                        cause_error=json.dumps(msg, ensure_ascii=False),
                    )
                # 响应状态
                status = msg["header"]["status"]
                # LLM服务的会话ID
                llm_service_sid = msg["header"]["sid"]
                # 检查是否为快速修复：如果sid的最后一个字符是'1'，则认为是快速修复，通常表示敏感内容被检测到，LLM未找到function_call字段
                if llm_service_sid[-1] == "1":
                    raise CustomException(
                        err_code=CodeEnum.SPARK_QUICK_REPAIR_ERROR,
                        err_msg="Sensitive content detected, LLM did not find function_call field",
                        cause_error="Sensitive content detected, LLM did not find function_call field",
                    )
                if status != 2:
                    continue
                # LLM的token花费，question_tokens\prompt_tokens\completion_tokens\total_tokens
                token_usage = msg["payload"]["usage"]["text"]
                # 检查消息中是否包含function_call字段，如果没有则抛出异常，表示LLM未正确返回函数调用结果
                if "function_call" not in msg["payload"]["choices"]["text"][0]:
                    raise CustomException(
                        err_code=CodeEnum.SPARK_FUNCTION_NOT_CHOICE_ERROR,
                        err_msg="Cannot find function_call field in LLM response",
                        cause_error="Cannot find function_call field in LLM response",
                    )

                name = msg["payload"]["choices"]["text"][0]["function_call"]["name"]
                arguments = msg["payload"]["choices"]["text"][0]["function_call"][
                    "arguments"
                ]
                return name, token_usage, arguments
            # 捕获WebSocket连接关闭异常，并将其封装为CustomException，包含错误码、错误信息和原始异常信息
            except websockets.ConnectionClosed:
                raise CustomException(
                    err_code=CodeEnum.SPARK_REQUEST_ERROR,
                    err_msg="WebSocket connection closed",
                    cause_error="WebSocket connection closed",
                )
            # 捕获其他可能的异常，并将其封装为CustomException，包含错误码、错误信息和原始异常信息
            except Exception as e:
                raise CustomException(
                    err_code=CodeEnum.SPARK_REQUEST_ERROR,
                    err_msg=f"{e}",
                    cause_error=f"{e}",
                )

    """
    同步监听等待响应信息，返回function_call结果，包含function_name、token_usage、arguments信息
    """
    def _process_message(
        self, msg: dict, span: Span
    ) -> tuple[str | None, dict | None, str | None]:
        """
        Process a single function call message from the API response.

        :param msg: Message dictionary from Spark API
        :param span: Tracing span for logging
        :return: Tuple containing (function_name, token_usage, arguments) or (None, None, None) if not ready
        """
        span.add_info_events(
            {"function_call_recv": json.dumps(msg, ensure_ascii=False)}
        )
        code = msg["header"]["code"]
        if code != 0:
            raise CustomException(
                err_code=CodeConvert.sparkCode(code),
                cause_error=json.dumps(msg, ensure_ascii=False),
            )
        status = msg["header"]["status"]
        llm_service_sid = msg["header"]["sid"]
        # Check if it's a quick repair: if the last character of sid is '1', it's a quick repair
        if llm_service_sid[-1] == "1":
            raise CustomException(
                err_code=CodeEnum.SPARK_QUICK_REPAIR_ERROR,
                err_msg="Sensitive content detected, LLM did not find function_call field",
                cause_error="Sensitive content detected, LLM did not find function_call field",
            )
        if status != 2:
            return None, None, None
        token_usage = msg["payload"]["usage"]["text"]
        if "function_call" not in msg["payload"]["choices"]["text"][0]:
            raise CustomException(
                err_code=CodeEnum.SPARK_FUNCTION_NOT_CHOICE_ERROR,
                err_msg="Cannot find function_call field in LLM response",
                cause_error="Cannot find function_call field in LLM response",
            )

        name = msg["payload"]["choices"]["text"][0]["function_call"]["name"]
        arguments = msg["payload"]["choices"]["text"][0]["function_call"]["arguments"]
        return name, token_usage, arguments
    """
    LLM API调用入口，封装了WebSocket连接、消息发送和结果接收的完整流程
    """
    async def async_call_spark_fc(
        self,
        user_input: str,
        span: Span,
        event_log_node_trace: NodeLog | None = None,
        history: Optional[list[SparkAiMessage]] = None,
        function: Optional[list[Function]] = None,
    ) -> tuple[str, dict, str]:
        """
        Asynchronously call the Spark Function Call API.

        :param user_input: User's input message
        :param span: Tracing span for logging
        :param event_log_node_trace: Optional node trace logger
        :param history: Optional conversation history
        :param function: Optional list of available functions
        :return: Tuple containing (function_name, token_usage, arguments)
        """
        # 讯飞的WebSocket鉴权是拼接在URL参数中的，因此请求连接时要生成带鉴权参数的URL
        url = self.assemble_url(span)
        # 用户的输入记录到链路追踪
        span.add_info_events({"user_input": user_input})
        # 添加历史记录
        usr_message = []
        if history:
            for h in history:
                usr_message.append(h.dict())
            span.add_info_events(
                {"history": json.dumps(usr_message, ensure_ascii=False)}
            )
        fc_message = []
        # 添加工具列表
        if function:
            for fc in function:
                fc_message.append(fc.dict())
        usr_message.append({"role": "user", "content": user_input})
        # 请求体
        payload = self.assemble_payload(usr_message, fc_message)
        if event_log_node_trace:
            event_log_node_trace.append_config_data(json.loads(payload))

        try:
            # 建立异步WebSocket连接
            async with websockets.connect(
                url, ping_interval=None, ping_timeout=None
            ) as ws_handle:
                # 发送请求载荷
                await ws_handle.send(payload)
                span.add_info_events({"function_call_send": payload})
                # 将创建起的websocket连接实例和span传递给接收消息的函数，等待并处理返回的结果
                return await self._recv_messages(ws_handle, span)
        except websockets.ConnectionClosedError as conn_err:
            span.add_error_event(f"WebSocket connection error: {conn_err}")
            raise CustomException(
                err_code=CodeEnum.SPARK_REQUEST_ERROR,
                err_msg=f"WebSocket connection closed abnormally, {conn_err}",
                cause_error=f"WebSocket connection closed abnormally, {conn_err}",
            )
        except websockets.WebSocketException as err:
            span.add_error_event(f"WebSocket exception: {err}")
            raise CustomException(
                err_code=CodeEnum.SPARK_REQUEST_ERROR,
                err_msg=f"WebSocket connection exception, {err}",
                cause_error=f"WebSocket connection exception, {err}",
            )
