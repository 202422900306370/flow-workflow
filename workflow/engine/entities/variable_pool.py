import ast
import asyncio
import copy
import re
from enum import Enum, unique
from typing import Any, Dict, Optional, cast

from common.utils.json_schema.json_schema_cn import CNValidator

from workflow.consts.engine.value_type import ValueType
from workflow.domain.entities.chat import HistoryItem
from workflow.engine.entities.history import History
from workflow.engine.entities.node_entities import NodeType
from workflow.engine.entities.workflow_dsl import InputSchema, Node, NodeData, NodeRef
from workflow.engine.nodes.entities.node_run_result import NodeRunResult
from workflow.exception.e import CustomException
from workflow.exception.errors.err_code import CodeEnum
from workflow.extensions.otlp.trace.span import Span
from workflow.infra.providers.llm.iflytek_spark.schemas import SparkAiMessage


class RefNodeInfo:
    """
    Information about a referenced node in variable resolution.
    """

    ref_node_id: str = ""
    ref_var_name: str = ""
    ref_var_type: str = ""
    literal_var_value: str = ""
    llm_resp_format: Optional[int] = None

    def __init__(
            self,
            ref_node_id: str,
            ref_var_name: str,
            ref_var_type: str,
            literal_var_value: str,
            llm_resp_format: Optional[int],
    ):
        """
        Initialize reference node information.

        :param ref_node_id: ID of the referenced node
        :param ref_var_name: Name of the referenced variable
        :param ref_var_type: Type of the referenced variable
        :param literal_var_value: Literal value if variable type is literal
        :param llm_resp_format: LLM response format if referencing LLM node
        """
        self.ref_node_id = ref_node_id
        self.ref_var_name = ref_var_name
        self.ref_var_type = ref_var_type
        self.literal_var_value = literal_var_value
        self.llm_resp_format = llm_resp_format

"""
生成映射表的key，格式为nodeID-variableName
"""
def assemble_mapping_key(node_id: str, val: str) -> str:
    """
    Assemble a mapping key from node ID and value.

    :param node_id: Node identifier
    :param val: Value identifier
    :return: Combined mapping key
    """
    return f"{node_id}-{val}"

"""
递归循环数组或对象，直到找到最终的值
"""
def iteration_array(content: Any, schemas: dict, key_list: list) -> Any:
    """
    Iterate through nested array/object structures based on key list and schema.

    :param content: Content to iterate through
    :param schemas: Schema definition for the content
    :param key_list: List of keys to navigate through
    :return: Extracted value based on key navigation
    """
    mapping_value: Any = content
    mapping_schema: dict = cast(dict, schemas)  # Ensure not None
    key_type: str = mapping_schema.get("type", "")
    key_i = 0
    for key in key_list:
        if key_i == 0:
            key_i += 1
            continue
        mapping_schema = cast(dict, mapping_schema)
        if key_type == "array":
            mapping_schema = cast(dict, mapping_schema.get("items", {}))
            array_type = mapping_schema.get("type")
            if array_type == "object":
                mapping_schema = cast(dict, mapping_schema.get("properties", {}))
                if key not in mapping_schema:
                    raise Exception(f"key {key} does not exist")
                mapping_schema = cast(dict, mapping_schema[key])
                key_type = mapping_schema.get("type", "")

                # Ensure mapping_value is iterable list
                mapping_value = cast(list, mapping_value)
                return [
                    iteration_array(
                        value.get(key, schema_type_default_value.get(key_type)),
                        mapping_schema,
                        key_list[key_i:],
                    )
                    for value in mapping_value
                ]
            else:
                return mapping_value
        elif key_type == "object":
            mapping_schema = cast(dict, mapping_schema.get("properties", {}))
            if key not in mapping_schema:
                raise Exception(f"key {key} does not exist")
            mapping_schema = cast(dict, mapping_schema[key])
            key_type = mapping_schema.get("type", "")
            mapping_value = mapping_value.get(
                key, schema_type_default_value.get(key_type)
            )

        else:
            return mapping_value
        key_i += 1
    return mapping_value


# Default values for different schema types
schema_type_default_value = {
    "string": "",
    "number": 0.0,
    "object": {},
    "array": [],
    "boolean": False,
    "integer": 0,
}

# Mapping from schema types to Python types
schema_type_map_python: dict[str, list] = {
    "string": [str],
    "number": [float, int],
    "object": [dict],
    "array": [list],
    "boolean": [bool],
    "integer": [int],
}

"""
提取最前面的变量名，支持点分隔符的复杂表达式
"""


def extract_variable_name(expression: str) -> Optional[str]:
    """
    Extract variable name from expression using regex.

    :param expression: Expression to extract variable name from
    :return: Extracted variable name or None if not found
    """
    # Use regex to extract variable name
    match = re.match(r"^[a-zA-Z0-9_]+", expression)
    if match:
        return match.group(0)
    return None


@unique
class ParamKey(str, Enum):
    """
    Enumeration of system parameter keys.
    """

    FlowId = "flow_id"
    FlowOutputMode = "flow_output_mode"
    IsRelease = "is_release"


class SystemParams:
    """
    Manages system parameters for workflow execution.
    """

    def __init__(self) -> None:
        self._data: dict[ParamKey, Any] = {}

    def set(
            self, key: ParamKey, value: Any, *, node_id: Optional[str] = None
    ) -> "SystemParams":
        """
        Set a system parameter value.

        :param key: Parameter key
        :param value: Parameter value
        :param node_id: Optional node ID for node-specific parameters
        :return: Self for method chaining
        """
        if node_id is None:
            self._data[key] = value
        else:
            if key not in self._data or not isinstance(self._data[key], dict):
                self._data[key] = {}
            self._data[key][node_id] = value
        return self

    def get(
            self, key: ParamKey, *, node_id: Optional[str] = None, default: Any = None
    ) -> Any:
        """
        Get a system parameter value.

        :param key: Parameter key
        :param node_id: Optional node ID for node-specific parameters
        :param default: Default value if parameter not found
        :return: Parameter value or default
        """
        if node_id is None:
            return self._data.get(key, default)
        else:
            node_dict = self._data.get(key)
            if isinstance(node_dict, dict):
                return node_dict.get(node_id, default)
            return default

    def update(self, **kwargs: Any) -> "SystemParams":
        """
        Update multiple system parameters.

        :param kwargs: Key-value pairs of parameters to update
        :return: Self for method chaining
        """
        for k, v in kwargs.items():
            self._data[ParamKey(k)] = v
        return self


"""
变量池
"""


class VariablePool:
    """
    Variable pool system for managing workflow variables and their values.
    """
    # 节点协议列表
    node_protocol: list[Node] = []
    # JSON Schema验证模板，用于校验节点输出数据的合法性
    validate_template = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "properties": {},
    }

    def __init__(self, protocol: list[Node]):
        """
        Initialize the variable pool with node protocol.

        :param protocol: List of nodes defining the workflow protocol
        """
        # 输入变量映射表，key格式为nodeID-variableName，value包含变量值和变量协议定义,存储格式为：{ "node_id-var_name": { "value": Any, "schema": InputSchema } }
        self.input_variable_mapping: Dict[str, Any] = {}
        # 输出变量映射表，对应每个节点产生的输出结果，key格式为nodeID-variableName，value包含变量值、变量协议定义和是否必填,存储格式为：{ "node_id-var_name": { "value": Any, "schema": dict, "required": bool } }
        self.output_variable_mapping: Dict[str, Any] = {}
        if not protocol:
            raise CustomException(
                err_code=CodeEnum.ENG_PROTOCOL_VALIDATE_ERROR,
                err_msg="Node configuration information not found",
            )
        # 当前工作流包含的所有节点对象列表
        self.nodes = protocol
        #
        self.protocol_inputs_parser()
        self.protocol_outputs_parser()
        # 历史记录映射表 ( 按node_id存储对话上下文 )，key为nodeID，value为该节点的聊天历史记录列表，存储格式为：{ "node_id": [ { "role": "user/assistant", "content": "xxx" }, ... ] }
        self.history_mapping: Dict[str, Any] = {}
        # 流式输出数据映射表，key为nodeID，value为一个字典，包含流式输出数据的不同部分（如文本、图片等）的异步队列，存储格式为：{ "node_id": { "text": asyncio.Queue, "image": asyncio.Queue, ... } }
        self.stream_data: Dict[str, Dict[str, asyncio.Queue]] = {}
        # 当前对话唯一标识
        self.chat_id: str = ""
        # 升级版的历史管理对象
        self.history_v2: Optional[History] = None
        # 标志位字典，记录流式节点是否已经发送了第一个Token，key为nodeID，value为布尔值，存储格式为：{ "node_id": True/False }
        self.stream_node_has_sent_first_token: Dict[str, bool] = (
            {}
        )
        # 系统参数管理对象，提供统一接口来设置和获取系统参数，如flow_id、flow_output_mode等
        self.system_params = SystemParams()

    def __deepcopy__(self, memo: dict) -> "VariablePool":
        return self.__class__.deepcopy(self)

    @classmethod
    def deepcopy(cls, src: "VariablePool") -> "VariablePool":
        """
        Create a deep copy of the variable pool.

        :param src: Source variable pool to copy
        :return: Deep copy of the variable pool
        """
        # Create new instance based on original nodes
        new_vp = cls(copy.deepcopy(src.nodes))

        # Copy each attribute (can decide between deep copy or shallow copy as needed)
        new_vp.input_variable_mapping = copy.deepcopy(src.input_variable_mapping)
        new_vp.output_variable_mapping = copy.deepcopy(src.output_variable_mapping)
        new_vp.history_mapping = copy.deepcopy(src.history_mapping)
        new_vp.stream_data = src.stream_data
        new_vp.chat_id = src.chat_id
        new_vp.history_v2 = copy.deepcopy(src.history_v2)
        new_vp.system_params = src.system_params

        return new_vp

    """
    指定节点的首帧发送状态设为True
    """

    def set_stream_node_has_sent_first_token(self, node_id: str) -> None:
        """
        Mark that a streaming node has sent its first token.

        :param node_id: ID of the streaming node
        """
        self.stream_node_has_sent_first_token[node_id] = True

    """
    通过查询标志位字典，查找指定节点是否开始输出第一个Token
    """

    def get_stream_node_has_sent_first_token(self, node_id: str) -> bool:
        """
        Check if a streaming node has sent its first token.

        :param node_id: ID of the streaming node
        :return: True if first token has been sent, False otherwise
        """
        if node_id not in self.stream_node_has_sent_first_token:
            self.stream_node_has_sent_first_token[node_id] = False
            return False
        return self.stream_node_has_sent_first_token[node_id]

    def get_node_protocol(self, node_id: str) -> NodeData:
        """
        Get the protocol data for a specific node.

        :param node_id: ID of the node
        :return: Node data protocol
        :raises CustomException: If node is not found
        """
        for node in self.nodes:
            if node_id == node.id:
                return node.data

        raise CustomException(
            err_code=CodeEnum.ENG_PROTOCOL_VALIDATE_ERROR,
            err_msg=f"Node configuration information not found, node id = {node_id}",
        )

    """
    协议解析inputs配置，生成输入变量映射表
    """

    def protocol_inputs_parser(self) -> None:
        """
        Parse protocol inputs and populate input variable mapping.
        """
        for node in self.nodes:
            node_id = node.id
            if not node_id:
                raise CustomException(
                    err_code=CodeEnum.ENG_PROTOCOL_VALIDATE_ERROR,
                    err_msg="Node ID is empty",
                    cause_error="Node ID is empty",
                )
            node_inputs = node.data.inputs

            for node_input in node_inputs:
                # 输入参数名
                input_key = node_input.name
                input_schema = node_input.input_schema
                # 输入参数的取值方式 (literal\ref)
                input_value = input_schema.value
                # 输入参数的类型 (string\number\object\array\boolean\integer)
                json_input_type = input_schema.type
                python_input_type_list = schema_type_map_python.get(json_input_type, [])
                input_content: Any = ""
                """
                字面量特殊处理，针对bool、不匹配类型的万能解析器
                """
                if input_value.type == ValueType.LITERAL.value:
                    input_content = input_value.content
                    input_content_org = input_content
                    type_match = any(
                        isinstance(input_content, t) for t in python_input_type_list
                    )
                    if not type_match:
                        if json_input_type == "boolean":
                            input_content = (
                                False
                                if input_content == "false" or input_content == "False"
                                else True
                            )
                        else:
                            try:
                                # 将字符串形式的字面量 ( list\dict\number等 ) 安全转换为对应的Python对象
                                input_content = ast.literal_eval(input_content)
                            except Exception:
                                raise Exception(
                                    f"Failed to convert literal value {input_key} to type {json_input_type}, literal value: {input_content_org}"
                                )
                mapping_value = {"value": input_content, "schema": input_schema}
                # 生成映射表的Key:nodeID-variableName
                mapping_key = assemble_mapping_key(node_id, input_key)
                self.input_variable_mapping.update({mapping_key: mapping_value})

    """
    协议解析outputs配置，生成输出变量映射表
    """

    def protocol_outputs_parser(self) -> None:
        """
        Parse protocol outputs and populate output variable mapping.
        """
        for node in self.nodes:
            output_nodes = node.data.outputs
            for output_node in output_nodes:
                output_key = output_node.name
                output_schema = output_node.output_schema
                output_required = output_node.required
                output_content = schema_type_default_value.get(
                    output_schema.get("type", "")
                )
                if "default" in output_schema:
                    output_content = output_schema.get("default")
                mapping_value = {
                    "value": output_content,
                    "schema": output_schema,
                    "required": output_required,
                }
                mapping_key = assemble_mapping_key(node.id, output_key)
                self.output_variable_mapping.update({mapping_key: mapping_value})

    """
    外部传入的对话历史保存到映射表
    """

    def add_history(self, history_lists: list[dict]) -> None:
        """
        Add chat history for nodes.

        :param history_lists: List of history dictionaries containing node ID and chat history
        """
        if not history_lists:
            return
        # Store history in dict with node ID as key and chat history list as value
        for history in history_lists:
            node_id = history.get("nodeID", "")
            chat_history = history.get("chat_history", [])
            self.history_mapping.update({node_id: chat_history})

    """
    外部传入的HistoryItem类型的历史记录保存到映射表
    """

    def add_init_history(self, history_lists: list[HistoryItem]) -> None:
        """
        Initialize history with HistoryItem objects.

        :param history_lists: List of HistoryItem objects to initialize history
        """
        self.history_v2 = History()
        self.history_v2.init_history(history=history_lists)

    """
    将存储的原始历史字典，转化为SparkAiMessage对象列表返回
    """

    def get_history(self, node_id: str) -> list[SparkAiMessage]:
        """
        Get chat history for a specific node.

        :param node_id: ID of the node to get history for
        :return: List of SparkAiMessage objects representing the chat history
        """
        history: list[SparkAiMessage] = []
        if node_id not in self.history_mapping:
            return history

        for chat_history in self.history_mapping[node_id]:
            history.append(
                SparkAiMessage(
                    content=chat_history.get("content"), role=chat_history.get("role")
                )
            )
        return history

    """
    处理带有 <Bot> 标签的自定义对话格式。它会解析用户消息中的 Bot 指令，并重新拼接成助手（Assistant）的回复上下文
    """

    def get_aipensonal_history(self, node_id: str) -> list[SparkAiMessage]:
        """
        Get AI personal history for a specific node with special Bot tag processing.

        :param node_id: ID of the node to get AI personal history for
        :return: List of SparkAiMessage objects with processed Bot tags
        """
        history: list[SparkAiMessage] = []
        if node_id not in self.history_mapping:
            return history

        assistant_content = ""
        content = ""
        for chat_history in self.history_mapping[node_id]:
            if (
                    "<Bot>" in chat_history.get("content")
                    and chat_history.get("role") == "user"
            ):
                context = str.split(chat_history.get("content"), "<Bot>")
                content = context[0]
                assistant_content = "<Bot> " + context[1]
            elif chat_history.get("role") == "assistant":
                content = assistant_content + chat_history.get("content") + "<end>"

            history.append(
                SparkAiMessage(content=content, role=chat_history.get("role"))
            )
        return history

    def add_init_variable(
            self,
            node_id: str,
            key_name_list: list[str],
            value: dict,
            span: Span,
    ) -> None:
        """
        Initialize variables for a node with validation.

        :param node_id: ID of the node to initialize variables for
        :param key_name_list: List of variable names to initialize
        :param value: Dictionary containing variable values
        :param span: Span object for tracing and error reporting
        """
        self.do_validate(
            node_id=node_id, key_name_list=key_name_list, outputs=value, span=span
        )
        # Generate chat_id from span
        self.chat_id = span.chat_id
        for key in key_name_list:
            mapping_key = assemble_mapping_key(node_id, key)
            if mapping_key not in self.output_variable_mapping:
                span.add_error_event(f"input key {mapping_key} not exist")
                raise CustomException(
                    err_code=CodeEnum.VARIABLE_POOL_SET_PARAMETER_ERROR,
                    err_msg=f"Node {node_id} input parameter {mapping_key} does not exist",
                )
            mapping_value = self.output_variable_mapping[mapping_key]
            value_schema = mapping_value.get("schema")
            input_value_content = value.get(key)
            is_update = False
            python_schema_type = schema_type_map_python.get(
                value_schema.get("type"), []
            )
            for schema_type in python_schema_type:
                if isinstance(input_value_content, schema_type):
                    is_update = True
                    break
            if is_update:
                mapping_value.update({"value": input_value_content})

    def get_output_schema(self, node_id: str, key_name: str) -> Dict[str, Any]:
        """
        Get the output schema for a specific node and variable.

        :param node_id: ID of the node
        :param key_name: Name of the variable
        :return: Schema dictionary for the output variable, empty dict if not found
        """
        mapping_key = assemble_mapping_key(node_id, key_name)
        if mapping_key not in self.output_variable_mapping:
            return {}
        mapping_value = self.output_variable_mapping[mapping_key]
        value_schema = mapping_value.get("schema")
        return value_schema

    """
    获取目标节点的输出，支持点分隔符的高级查询
    """
    def get_output_variable(self, node_id: str, key_name: str, span: Span) -> Any:
        """
        Get output variable value for a specific node and variable name.

        :param node_id: 数据源于哪个节点
        :param key_name: 具体要获取的数据
        :param span: Span object for tracing
        :return: Value of the output variable
        """
        key_name_list = key_name.split(".")
        # 如果是简单查询，直接返回结果
        if len(key_name_list) == 1:
            mapping_key = assemble_mapping_key(node_id, key_name)
            output_value = self.output_variable_mapping[mapping_key].get("value")
            return output_value

        mapping_schema_orig = self.output_variable_mapping[
            assemble_mapping_key(node_id, key_name_list[0])
        ].get("schema")
        # 迭代过程中的当前值
        mapping_value: Any = None
        # 迭代过程中的当前Schema
        mapping_schema: Dict[str, Any] = {}
        # 当前变量的类型
        key_type: str = ""
        key_i = 0
        for key in key_name_list:
            if key_i == 0:
                # 生成查询映射表的Key
                mapping_key = assemble_mapping_key(node_id, key)
                # 映射表中查找value和schema
                mapping_value = cast(
                    Any, self.output_variable_mapping[mapping_key].get("value")
                )
                mapping_schema = cast(
                    Dict[str, Any],
                    self.output_variable_mapping[mapping_key].get("schema", {}),
                )
                key_type = cast(str, mapping_schema.get("type", ""))
                key_i += 1
                continue
            if key_type == "array":
                mapping_schema = cast(Dict[str, Any], mapping_schema.get("items", {}))
                array_type = cast(str, mapping_schema.get("type", ""))
                if array_type == "object":
                    # 获取对象的属性定义表
                    mapping_schema = cast(
                        Dict[str, Any], mapping_schema.get("properties", {})
                    )
                    # 查看key是否在Schema定义的属性里
                    if key not in mapping_schema:
                        cause_error = f"key {key} not in {mapping_schema_orig}"
                        msg = f"Node {node_id} does not have value {key}"
                        raise CustomException(
                            err_code=CodeEnum.VARIABLE_POOL_GET_PARAMETER_ERROR,
                            err_msg=msg,
                            cause_error=cause_error,
                        )
                    # Schema指针移动到key对应的子 Schema上
                    mapping_schema = cast(Dict[str, Any], mapping_schema[key])
                    # 更新当前的key，用于下一次判断
                    key_type = cast(str, mapping_schema.get("type", ""))

                    mapping_value = cast(list, mapping_value)
                    """
                    数组投影
                    """
                    mapping_value = [
                        # 字段递归深挖
                        iteration_array(
                            # 如果是数组，继续往下找；如果是对象，直接获取key对应的值；如果是基本类型，获取key对应的值或者默认值
                            cast(dict, value).get(
                                key, schema_type_default_value.get(key_type)
                            ),
                            # 当前获取对象的属性定义表
                            mapping_schema,
                            # 剩余的key字段列表
                            key_name_list[key_i:],
                        )
                        for value in mapping_value
                    ]
                    return mapping_value
                else:
                    return mapping_value
            elif key_type == "object":
                mapping_schema = cast(
                    Dict[str, Any], mapping_schema.get("properties", {})
                )
                if key not in mapping_schema:
                    cause_error = f"key {key} not in {mapping_schema_orig}"
                    msg = f"Node {node_id} does not have value {key}"
                    raise CustomException(
                        err_code=CodeEnum.VARIABLE_POOL_GET_PARAMETER_ERROR,
                        err_msg=msg,
                        cause_error=cause_error,
                    )
                mapping_schema = cast(Dict[str, Any], mapping_schema[key])
                key_type = cast(str, mapping_schema.get("type", ""))
                mapping_value = cast(dict, mapping_value).get(
                    key, schema_type_default_value.get(key_type)
                )
            else:
                return mapping_value
            key_i += 1
        return mapping_value

    """
    追溯变量的来源
    """

    def get_variable_ref_node_id(
            self, node_id: str, key_name: str, span: Optional[Span] = None
    ) -> RefNodeInfo:
        """
        Get the referenced node ID for a variable.

        :param node_id: ID of the current node
        :param key_name: Name of the variable to get reference for
        :param span: Optional span object for tracing
        :return: RefNodeInfo object containing reference information
        """
        ref_node_id = ""
        ref_var_name = ""
        ref_var_type = ""
        literal_var_value = (
            ""  # Only has value when ref_var_type==literal, contains literal value
        )
        llm_resp_format = None  # Only has value when referencing LLM node
        # Handle complex types
        key_name_ = extract_variable_name(key_name)
        if not key_name_:
            raise CustomException(err_code=CodeEnum.VARIABLE_PARSE_ERROR)
        mapping_key = assemble_mapping_key(node_id, key_name_)
        if mapping_key in self.input_variable_mapping:
            input_value = self.input_variable_mapping[mapping_key]
            input_schema: InputSchema = input_value.get("schema")
            ref_var_type = input_schema.value.type
            ref_content = input_schema.value.content
            if ref_var_type == ValueType.LITERAL.value:
                ref_node_id = node_id
                ref_var_name = input_value.get("name")
                literal_var_value = str(ref_content)
            elif ref_var_type == ValueType.REF.value and isinstance(
                    ref_content, NodeRef
            ):
                ref_node_id = ref_content.nodeId
                ref_var_name = ref_content.name
                if ref_node_id.split(":")[0] == NodeType.LLM.value:
                    for one in self.nodes:
                        one_node_id = one.id
                        if one_node_id == ref_node_id:
                            llm_resp_format = one.data.nodeParam.get("respFormat", 0)
            else:
                # Error: protocol issue
                raise CustomException(err_code=CodeEnum.VARIABLE_PARSE_ERROR)
        return RefNodeInfo(
            ref_node_id=ref_node_id,
            ref_var_name=ref_var_name,
            ref_var_type=ref_var_type,
            literal_var_value=literal_var_value,
            llm_resp_format=llm_resp_format or 0,
        )

    """
    获取节点输入变量的入口
    先查 input_variable_mapping。如果是字面量直接返回；如果是引用 (Reference)，则根据引用指向的 nodeId 和 name 去调用 get_output_variable 获取目标节点的输出
    """

    def get_variable(self, node_id: str, key_name: str, span: Span) -> Any:
        """
        Get variable value by mapping key.

        :param node_id: ID of the node
        :param key_name: Name of the variable
        :param span: Span object for tracing
        :return: Variable value
        """
        try:
            key_name_ = key_name.split(".")[0]
            mapping_key = assemble_mapping_key(node_id, key_name_)
            if mapping_key in self.input_variable_mapping:
                input_value = self.input_variable_mapping[mapping_key]
                input_schema: InputSchema = input_value.get("schema")
                if input_schema.value.type == ValueType.LITERAL.value:
                    return input_value.get("value")
                else:
                    ref_content = input_schema.value.content
                    node_id = (
                        ref_content.nodeId if isinstance(ref_content, NodeRef) else ""
                    )
                    node_value = (
                        ref_content.name if isinstance(ref_content, NodeRef) else ""
                    )
                    return self.get_output_variable(
                        node_id=node_id, key_name=node_value, span=span
                    )
            if mapping_key in self.output_variable_mapping:
                # Support nested access like input.iii.yyy
                output_value = self.get_output_variable(
                    node_id=node_id, key_name=key_name, span=span
                )
                return output_value
        except Exception as e:
            raise Exception(f"get variable error: {e}")

    def add_end_node_variable(
            self, node_id: str, key_name_list: list[str], value: NodeRunResult
    ) -> None:
        """
        Add variables for end node.

        :param node_id: ID of the end node
        :param key_name_list: List of variable names to add
        :param value: NodeRunResult containing output values
        """
        output_value = value.outputs
        for key in key_name_list:
            key_mapping = assemble_mapping_key(node_id, key)
            self.input_variable_mapping[key_mapping].update(
                {"value": output_value.get(key)}
            )

    """
    输出节点的强类型校验，检查节点输出是否符合协议要求的类型和required约束
    """

    def do_validate(
            self,
            node_id: str,
            key_name_list: list[str],
            outputs: dict,
            span: Optional[Span] = None,
    ) -> None:
        """
        Validate output values against schema definitions.

        :param node_id: ID of the node to validate
        :param key_name_list: List of variable names to validate
        :param outputs: Dictionary containing output values to validate
        :param span: Optional span object for tracing
        :raises Exception: If validation fails
        """
        required = []
        schemas: dict = copy.deepcopy(self.validate_template)
        for mapping_key in self.output_variable_mapping.keys():
            if mapping_key.startswith(node_id):
                mapping_value = self.output_variable_mapping[mapping_key]
                value_schema = mapping_value.get("schema")
                key = mapping_key.split(f"{node_id}-")[-1]
                schemas["properties"].update({key: value_schema})
                if mapping_value.get("required", False):
                    required.append(key)
        if required:
            schemas.update({"required": required})
        er_msgs = [
            f"Field: {er['schema_path']}, Error: {er['message']}"
            for er in CNValidator(schemas).validate(outputs)
        ]
        if er_msgs:
            raise Exception(f"{';'.join(er_msgs)}")

    """
    节点运行结束后，输出结果写入变量池
    """

    def add_variable(
            self,
            node_id: str,
            key_name_list: list[str],
            value: NodeRunResult,
            span: Span,
    ) -> None:
        """
        Add variables to the variable pool with validation.

        :param node_id: ID of the node
        :param key_name_list: List of variable names to add
        :param value: NodeRunResult containing output and error values
        :param span: Span object for tracing
        """
        output_value = value.outputs
        if node_id.split(":")[0] == "node-end":
            self.add_end_node_variable(node_id, key_name_list, value)
            return
        self.do_validate(
            node_id=node_id,
            key_name_list=key_name_list,
            outputs=output_value,
            span=span,
        )
        for key in key_name_list:
            mapping_key = assemble_mapping_key(node_id, key)
            if mapping_key not in self.output_variable_mapping:
                continue
            if key in output_value:
                self.output_variable_mapping[mapping_key].update(
                    {"value": output_value.get(key)}
                )
            else:
                span.add_info_event(
                    f"variable_pool add_variable: {key} not in {output_value}"
                )
        # Special handling: add error results
        mapping_key = assemble_mapping_key(node_id, "errorCode")
        mapping_value = {
            "value": value.error_outputs.get("errorCode", 0),
            "schema": {"description": "Node error code", "type": "integer"},
            "required": False,
        }
        self.output_variable_mapping.update({mapping_key: mapping_value})
        mapping_key = assemble_mapping_key(node_id, "errorMessage")
        mapping_value = {
            "value": value.error_outputs.get("errorMessage", ""),
            "schema": {"description": "Node error message", "type": "string"},
            "required": False,
        }
        self.output_variable_mapping.update({mapping_key: mapping_value})
