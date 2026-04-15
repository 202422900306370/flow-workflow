"""
Node Registry Module

This module provides a centralized registry for all workflow node types and their
corresponding implementation classes. It serves as a factory registry that maps
node type identifiers to their respective node classes for dynamic instantiation.

The registry includes all supported node types in the workflow engine, from basic
nodes like start/end to complex nodes like LLM, decision-making, and iteration nodes.
"""

from workflow.engine.nodes.agent.agent_node import AgentNode
from workflow.engine.nodes.code.code_node import CodeNode
from workflow.engine.nodes.decision.decision_node import DecisionNode
from workflow.engine.nodes.end.end_node import EndNode
from workflow.engine.nodes.flow.flow_node import FlowNode
from workflow.engine.nodes.global_variables.global_variables_node import (
    GlobalVariablesNode,
)
from workflow.engine.nodes.if_else.if_else_node import IFElseNode
from workflow.engine.nodes.iteration.iteration_node import (
    IterationEndNode,
    IterationNode,
    IterationStartNode,
)
from workflow.engine.nodes.knowledge.knowledge_node import KnowledgeNode
from workflow.engine.nodes.knowledge_pro.knowledge_pro_node import KnowledgeProNode
from workflow.engine.nodes.llm.spark_llm_node import SparkLLMNode
from workflow.engine.nodes.message.message_node import MessageNode
from workflow.engine.nodes.params_extractor.pe_node import ParamsExtractorNode
from workflow.engine.nodes.pgsql.pgsql_node import PGSqlNode
from workflow.engine.nodes.plugin_tool.plugin_node import PluginNode
from workflow.engine.nodes.question_answer.question_answer_node import (
    QuestionAnswerNode,
)
from workflow.engine.nodes.rpa.rpa_node import RPANode
from workflow.engine.nodes.start.start_node import StartNode
from workflow.engine.nodes.text_joiner.text_joiner_node import TextJoinerNode

# TODO: Implement automatic loading mechanism for dynamic node discovery
# Registry mapping node types to their corresponding node classes
# This dictionary serves as a factory registry for creating node instances
tool_classes = {
    "ifly-code": CodeNode,  # 代码执行节点，编写代码对上有节点数据进行处理
    "node-start": StartNode,  # 开始节点
    "node-end": EndNode,  # 结束节点
    "plugin": PluginNode,  # 插件适配器节点，调用API服务
    "knowledge-base": KnowledgeNode,  # RAG检索节点
    "knowledge-pro-base": KnowledgeProNode,  # 增强型检索节点
    "extractor-parameter": ParamsExtractorNode,  # 参数提取节点，从自然语言中提取结构化参数
    "spark-llm": SparkLLMNode,  # LLM节点
    "decision-making": DecisionNode,  # 语义路由，根据LLM意图识别功能，动态决定接下来的执行路径
    "if-else": IFElseNode,  # 条件分支
    "message": MessageNode,  # 实时反馈
    "iteration": IterationNode,  # 循环节点
    "iteration-node-start": IterationStartNode,  # 循环开始节点
    "iteration-node-end": IterationEndNode,  # 循环结束节点
    "text-joiner": TextJoinerNode,  # 文本拼接节点
    "node-variable": GlobalVariablesNode,  # 状态管理，在当前执行周期中读写全局变量，实现跨节点的信息持久化存储
    "flow": FlowNode,  # 子工作流调用节点，支持调用另一个工作流作为子流程执行
    "agent": AgentNode,  # 智能体节点，工作流中嵌入一个具备COT能力的独立agent
    "question-answer": QuestionAnswerNode,  # 专用问答节点，继承上下文管理和prompt模板
    "database": PGSqlNode,  # PGSql数据库节点，处理数据库操作
    "rpa": RPANode,  # 流程自动化节点，集成RPA工具实现桌面自动化操作
}
