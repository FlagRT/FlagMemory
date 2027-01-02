"""`flagmemory.events` —— 事件总线叶子包（事件类型、种类枚举、总线本体）。

只依赖标准库的叶子包：池、分层存储管理器、装配层都只**向下**依赖它，彼此不互相依赖
（ADR-0057 §3.2）。**本批（第一批）只有数据与订阅机制，没有任何发射点**——枚举立齐
不等于能力齐，逐条见 `types.EMITTER_PLAN`。

导出：

- `EventKind` / `Trigger`：事件种类与触发原因枚举（今天全部没有发射点）
- `EMITTER_PLAN`：发射点归属表（每种事件拟由哪一批发射，或今天无路径）
- `RECOVERABLE_KINDS` / `ABNORMAL_KINDS`：按定义必须标「可恢复·非异常」/「异常」的种类
- `Event`：不可变事件记录
- `EventBus` / `Subscription` / `Cursor` / `BusStats`：有界环形总线与订阅设施
- `DEFAULT_CAPACITY` / `THREADING_CONTRACT`：环容量缺省值与单线程契约原文
"""

from .bus import (
    DEFAULT_CAPACITY,
    THREADING_CONTRACT,
    BusStats,
    Cursor,
    EventBus,
    Subscription,
)
from .types import (
    ABNORMAL_KINDS,
    EMITTER_PLAN,
    RECOVERABLE_KINDS,
    Event,
    EventKind,
    Trigger,
)

__all__ = [
    "ABNORMAL_KINDS",
    "BusStats",
    "Cursor",
    "DEFAULT_CAPACITY",
    "EMITTER_PLAN",
    "Event",
    "EventBus",
    "EventKind",
    "RECOVERABLE_KINDS",
    "Subscription",
    "THREADING_CONTRACT",
    "Trigger",
]
