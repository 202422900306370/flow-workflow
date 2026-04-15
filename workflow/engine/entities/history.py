from pydantic import BaseModel, Field

from workflow.domain.entities.chat import HistoryItem
from workflow.infra.providers.llm.iflytek_spark.schemas import SparkAiMessage

TOKEN_LIMITED = 0.95

"""
History实体类
"""
class History(BaseModel):
    """
    Manages conversation history with token and round limitations.
    """
    # 存储原始历史记录列表
    origin_history: list[HistoryItem] = []
    # 允许发送给大模型的最大Token数量
    max_token: int = 2048
    # 允许保留的最大对话轮数
    rounds: int = 1

    """
    初始化历史记录
    """
    def init_history(self, history: list[HistoryItem]) -> None:
        """
        Initialize the history with the provided history items.

        :param history: List of history items to initialize with
        """
        self.origin_history = history

    """
    历史记录瘦身，图像内容仅保留最后一张图像；其他内容按照轮数+token顺序裁剪
    """
    @staticmethod
    def process_history(
            data: list[HistoryItem], max_token: int, rounds: int
    ) -> list[HistoryItem]:
        """
        Process history data with token and round limitations.

        :param data: List of history items to process
        :param max_token: Maximum token limit
        :param rounds: Maximum number of conversation rounds
        :return: Processed list of history items
        """
        if not data:
            return []
        array = data

        # 将历史记录中的多模态数据（如图片）与文本数据分离，单独处理图片数据，保留最后一条图片信息
        images, others = ProcessArrayMethod.process_image_array(array)
        if images:
            images = [images[-1]]

        # 将消息按照时间顺序分组，每两条消息为一组，形成一个新的二维数组
        others_group = ProcessArrayMethod.group_array_by_quantity(
            array=others, quantity=2
        )

        # 基于轮数的裁剪，保留最后n轮的消息记录，每轮包含两条消息
        array_after_rounds = ProcessArrayMethod.process_array_by_rounds(
            array=others_group, rounds=rounds
        )

        # 基于Token的裁剪，按照时间顺序从最早的消息开始删除，直到满足Token限制
        array_after_tokens = ProcessArrayMethod.process_array_by_token(
            array=array_after_rounds, max_token=max_token
        )
        # 返回 {最后一张图片+基于轮数和Token裁剪后的消息记录}
        images.extend(ProcessArrayMethod.ungroup_array(array_after_tokens))
        return images

    @staticmethod
    def process_history_to_spark_message(
            array: list[HistoryItem],
    ) -> list[SparkAiMessage]:
        """
        Convert history items to Spark AI messages.

        :param array: List of history items to convert
        :return: List of Spark AI messages
        """
        history = []
        for item in array:
            history.append(
                SparkAiMessage(
                    content=item.content,
                    role=item.role,
                    content_type=(
                        item.content_type.value if item.content_type else "text"
                    ),
                )
            )
        return history


"""
历史记录管理的工具类
"""
class ProcessArrayMethod:
    """
    Utility methods for array processing in history management.
    """
    """
    计算Token估值，消息对象转换为字符串str，str*1.5作为Token的估值
    """
    @staticmethod
    def calculate_message_token(message: list | dict) -> int:
        """
        Calculate approximate token count for a message.

        :param message: Message to calculate tokens for
        :return: Approximate token count
        """
        # current_utf8_length += len(str(message).encode('utf-8'))
        # TO DEBUG
        current_utf8_length = int(len(str(message)) * 1.5)
        return current_utf8_length

    """
    长列表按照指定数量拆分成多个小列表  
    """
    @staticmethod
    def group_array_by_quantity(array: list, quantity: int) -> list:
        """
        Group array elements by specified quantity.

        :param array: Array to group
        :param quantity: Number of elements per group
        :return: Grouped array
        """
        return [array[i: i + quantity] for i in range(0, len(array), quantity)]

    """
    嵌套的二维列表还原为一维列表
    """
    @staticmethod
    def ungroup_array(array: list) -> list:
        """
        Flatten a grouped array back to a single list.

        :param array: Grouped array to flatten
        :return: Flattened array
        """
        return [item for sublist in array for item in sublist]

    """
    基于Token的动态裁剪
    """
    @staticmethod
    def process_array_by_token(array: list, max_token: int) -> list:
        """
        Process array by removing elements until token limit is satisfied.

        :param array: Array to process
        :param max_token: Maximum token limit
        :return: Processed array within token limit
        """
        result: list = []
        if not array:
            return result
        # 设定一个安全阈值，留出余量
        token_limited = int(max_token * TOKEN_LIMITED)
        # 计算token估值
        token = ProcessArrayMethod.calculate_message_token(array)
        # 当token估值超过限制，按数组的顺序从最早的元素开始删除，直到满足token限制
        while array and token > token_limited:
            array.pop(0)
            token = ProcessArrayMethod.calculate_message_token(array)
        result = array
        return result

    """
    基于轮数的裁剪，
    输入：一个消息数组，数组中的元素按照时间顺序排列；一个整数n，表示要保留的轮数。
    """
    @staticmethod
    def process_array_by_rounds(array: list, rounds: int) -> list:
        """
        Process array by limiting to the specified number of rounds.

        :param array: Array to process
        :param rounds: Maximum number of rounds to keep
        :return: Processed array with limited rounds
        """
        result: list = []
        if not array:
            return result
        delete_index = len(array) - rounds
        if delete_index < 0:
            result = array
        elif delete_index >= 0:
            result = array[delete_index:]
        return result

    """
    多模态数据分离，遍历消息列表，返回两个列表: 一个包含所有images信息，一个包含所有非images信息
    """
    @staticmethod
    def process_image_array(array: list[HistoryItem]) -> tuple[list, list]:
        """
        Separate image items from other items in the array.

        :param array: Array of history items to process
        :return: Tuple containing (images, others)
        """
        if not array:
            return [], []
        images = []
        others = []

        for item in array:
            if item.content_type == "image":
                images.append(item)
            else:
                others.append(item)
        return images, others


class EnableChatHistoryV2(BaseModel):
    """
    Enable chat history v2.

    :param is_enabled: Whether to enable chat history v2
    :param rounds: Maximum number of conversation rounds
    """

    is_enabled: bool = Field(default=False, alias="isEnabled")
    rounds: int = Field(default=1, gt=0, alias="rounds")
