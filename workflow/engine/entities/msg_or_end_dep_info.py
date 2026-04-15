from typing import Set

from pydantic import BaseModel

"""
Message节点 或 End节点的依赖信息
"""
class MsgOrEndDepInfo(BaseModel):
    """
    Dependency information for message or end nodes.
    """
    # 所有在拓扑结构 ( 逻辑依赖 )上，直接或间接指向该节点的上游节点ID
    node_dep: Set[str]
    # 所有在数据依赖上，所有提供输入变量的上游节点ID (包括直接或间接)
    data_dep: Set[str]
    # 路径可达性映射表，key:data_dep中的节点ID，value:从该节点到当前节点的路径上是否可达
    data_dep_path_info: dict[str, bool]
