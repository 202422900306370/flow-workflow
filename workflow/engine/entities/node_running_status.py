from asyncio import Event

from pydantic import Field


class NodeRunningStatus:
    """
    Tracks the execution status of a node using asyncio Events.
    """
    """
    Field():定义字段的元数据和验证规则，default_factory=Event表示默认值是一个新的Event实例
    """
    # 调度阶段，引擎已经为该节点创建了异步任务，该节点进入待执行序列
    start_with_thread: Event = Field(default_factory=Event)
    # 预处理阶段，
    pre_processing: Event = Field(default_factory=Event)
    # 正在执行阶段
    processing: Event = Field(default_factory=Event)
    # 执行完成，包括节点成功、失败、被跳过，都会进入该状态
    complete: Event = Field(default_factory=Event)

    """
    Node will not execute
    When complete = true and not_run = true, it means the node logic runs but actually doesn't execute
    """
    not_run: Event = Field(default_factory=Event)

    def __init__(self) -> None:
        """
        Initialize all status events for the node.
        """
        """
        Event():异步编程的一种同步原语，允许多个协程等待某个事件的发生
        .wait():阻塞当前协程，直到Event被设置为True
        .set():Event设置为True, 唤醒所有正在wait()当前节点的协程
        is_set():
        """
        self.start_with_thread = Event()  # 排队等待
        self.pre_processing = Event()  # 预处理
        self.processing = Event()  # 正在执行
        self.complete = Event()  # 执行完成
        self.not_run = Event()  # 逻辑跳过
