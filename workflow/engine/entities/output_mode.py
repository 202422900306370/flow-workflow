from enum import Enum


class EndNodeOutputModeEnum(Enum):
    """
    Enumeration of output modes for end nodes.
    """

    VARIABLE_MODE = 0  # 变量模式，返回一个JSON 或 dict，包含所有输出参数的值
    PROMPT_MODE = 1 # 提示词模式，返回一个字符串
    OLD_PROMPT_MODE = (
        2
    )
