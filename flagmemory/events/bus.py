"""事件总线：有界环形缓冲 + 两种订阅 + 序号缺口与重放（`flagmemory.events` 叶子包）。

依据 ADR-0057 §3.4 第一批：这里只有事件类型、种类枚举与总线本体，**没有任何发射点**。
池、分层存储管理器与装配层一行未改；本包只用标准库，不依赖 `flagmemory` 的任何其他
子包（池与分层管理器今后只**向下**依赖它）。

语义要点（逐条与 `tests/events/` 对应）：

- **默认关闭**：`EventBus()` 不显式给 `enabled=True` 就是关的。关闭时 `publish` 立刻
  返回 `None`：不分配序号、不占环位、不计计数、不调订阅者、不抛异常。
- **有界环形缓冲**：容量固定 `capacity`；满了**丢最旧**一条并 `dropped += 1`，发布
  永不阻塞（环满不堵、不等待、不做 IO）。
- **序号**：从 1 起严格连续递增、永不复用；被丢掉的事件留下**序号缺口**，订阅方可用
  `events_since` 首条是否跳号、或用 `missed_since` 取确数，丢了多少不许静默。
- **两种订阅**：回调推送 `subscribe(handler, kinds=...)`（发布当时就地投递，每条都收）；
  游标拉取 `cursor()` + `pull(cursor)`（只读环里还留着的，被挤掉的会跳号）。两条路读到
  的是同一份事件记录。
- **订阅者异常隔离**：回调抛出的 `Exception` 被就地吞下并计入 `stats.handler_errors`
  与 `stats.last_error`，其余订阅者照常收到，发布方（释放路径）绝不被订阅者的 bug
  打断。（`KeyboardInterrupt` 等 `BaseException` 不吞。）
- **重放**：`replay(from_seq=0)` 取序号**大于** `from_seq` 的已保留事件，与
  `events_since` / `pull` 同一套「大于」语义（`from_seq=0` 即环里全部）。
- **时间戳**：`time.monotonic_ns()`（构造时可注入时钟供单测）；同一总线内保证不降。

单线程契约：本包不启线程、不加锁、不引队列／多进程／异步设施；发布是同步就地投递，调用方跨线程共用一条总线时须自行串行化。
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Callable, Iterable

from .types import Event, EventKind

__all__ = [
    "DEFAULT_CAPACITY",
    "THREADING_CONTRACT",
    "BusStats",
    "Cursor",
    "EventBus",
    "Subscription",
]

#: 环容量缺省值（条）。够一个检查点到下一个检查点之间的事件量；配大了不贵、配小了丢最旧并计数。
DEFAULT_CAPACITY = 1024

#: 单线程契约原文（与模块 docstring 同一句；单测读它并核对 docstring 里确有这句）。
THREADING_CONTRACT = (
    "单线程契约：本包不启线程、不加锁、不引队列／多进程／异步设施；"
    "发布是同步就地投递，调用方跨线程共用一条总线时须自行串行化。"
)


@dataclass(frozen=True, slots=True)
class BusStats:
    """总线计数快照（每次读 `EventBus.stats` 现算一份，不可变，不随后续发布变化）。

    字段：

    - `enabled`：总线是否打开。
    - `capacity`：环容量（条）。
    - `published`：已分配序号的事件条数。
    - `delivered`：实际调用回调订阅者的次数（一个事件给 N 个订阅者算 N 次，含抛异常
      的那次调用；被种类过滤掉的不算）。
    - `dropped`：环满被挤掉的最旧事件条数（= 丢失量，与序号缺口一一对应）。
    - `handler_errors`：订阅者抛异常被隔离的次数。
    - `last_error`：最近一次被隔离异常的摘要「类型名: 消息」；没有则 None。
    - `oldest_seq`：环里最旧一条的序号；环空为 None。
    - `next_seq`：下一条要分配的序号（首条为 1，所以空总线是 1）。
    - `subscribers`：当前未关闭的回调订阅者个数。
    """

    enabled: bool
    capacity: int
    published: int
    delivered: int
    dropped: int
    handler_errors: int
    last_error: str | None
    oldest_seq: int | None
    next_seq: int
    subscribers: int


@dataclass
class Cursor:
    """游标拉取的位置：已消费到的序号（含）。0 表示一条都没读过。

    调用方只应通过 `EventBus.pull(cursor)` 推进它（`pull` 把 `last_seq` 挪到本次返回的
    最后一条）。漏读检测：`EventBus.missed_since(cursor.last_seq)`。
    """

    last_seq: int = 0


class Subscription:
    """一条回调订阅的句柄：`close()` 之后不再收到事件；也可用 `with` 托管自动退订。"""

    def __init__(
        self,
        bus: EventBus,
        handler: Callable[[Event], None],
        kinds: frozenset[EventKind] | None,
    ) -> None:
        self._bus = bus
        self._handler = handler
        self._kinds = kinds
        self._closed = False

    @property
    def closed(self) -> bool:
        """是否已退订。"""
        return self._closed

    @property
    def kinds(self) -> frozenset[EventKind] | None:
        """只收这些种类；None 表示全收。"""
        return self._kinds

    def close(self) -> None:
        """退订；重复调用无副作用。"""
        if self._closed:
            return
        self._closed = True
        self._bus._remove_subscription(self)

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _deliver(self, event: Event) -> None:
        if self._closed:
            return
        if self._kinds is not None and event.kind not in self._kinds:
            return
        self._bus._note_delivery()
        try:
            self._handler(event)
        except Exception as exc:  # 订阅者异常必须隔离：绝不打断发布方（显存释放路径）
            self._bus._note_handler_error(exc)


class EventBus:
    """有界环形事件总线：同步单线程发布，**默认关闭**。

    用法（第二批接入后，发射方拿到的就是这样一个对象）::

        bus = EventBus(enabled=True)
        sub = bus.subscribe(recorder, kinds=[EventKind.RELEASED])
        stored = bus.publish(Event(kind=EventKind.RELEASED, source="pool", object_id=7))
        sub.close()
    """

    def __init__(
        self,
        *,
        capacity: int = DEFAULT_CAPACITY,
        enabled: bool = False,
        clock: Callable[[], int] | None = None,
    ) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"capacity 必须是 >= 1 的整数，收到 {capacity!r}")
        if clock is not None and not callable(clock):
            raise TypeError("clock 必须是返回纳秒整数的可调用对象（缺省 time.monotonic_ns）")
        self._capacity = capacity
        self._enabled = bool(enabled)
        self._clock: Callable[[], int] = time.monotonic_ns if clock is None else clock
        self._ring: deque[Event] = deque()
        self._next_seq = 1
        self._last_ts_ns: int | None = None
        self._published = 0
        self._delivered = 0
        self._dropped = 0
        self._handler_errors = 0
        self._last_error: str | None = None
        self._subscriptions: list[Subscription] = []

    # ------------------------------------------------------------------
    # 只读属性
    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        """总线是否打开（默认 False）。"""
        return self._enabled

    @property
    def capacity(self) -> int:
        """环容量（条）。"""
        return self._capacity

    @property
    def stats(self) -> BusStats:
        """总线计数快照（不可变；每次现算一份）。"""
        oldest = self._ring[0].seq if self._ring else None
        return BusStats(
            enabled=self._enabled,
            capacity=self._capacity,
            published=self._published,
            delivered=self._delivered,
            dropped=self._dropped,
            handler_errors=self._handler_errors,
            last_error=self._last_error,
            oldest_seq=oldest,
            next_seq=self._next_seq,
            subscribers=sum(1 for sub in self._subscriptions if not sub._closed),
        )

    # ------------------------------------------------------------------
    # 发布
    # ------------------------------------------------------------------

    def publish(self, event: Event) -> Event | None:
        """发布一条事件并同步投递给全部回调订阅者；返回带序号与时间戳的那一条。

        关闭时是空操作：返回 None，不分配序号、不占环位、不计计数、不调订阅者。

        打开时：先写入环，再按订阅快照逐个投递。`seq` 与 `ts_ns` 由总线写入，调用方
        填的值被覆盖；入参事件不可变、原样不改。环满先丢最旧一条并 `dropped += 1`，
        发布不阻塞。订阅者抛出的 `Exception` 被隔离计数，本方法照样正常返回。

        回调里再发布（重入）是允许的：内层拿到更大的序号、环按序号有序；但同一事件的
        投递按调用栈进行，订阅方要按 `seq` 排序理解顺序。
        """
        if not self._enabled:
            return None
        if not isinstance(event, Event):
            raise TypeError(f"publish 只接受 Event，收到 {type(event).__name__}")
        ts_ns = self._stamp_ts_ns()
        seq = self._next_seq
        stored = replace(event, seq=seq, ts_ns=ts_ns)
        self._next_seq = seq + 1
        self._published += 1
        if len(self._ring) == self._capacity:
            self._ring.popleft()
            self._dropped += 1
        self._ring.append(stored)
        for sub in tuple(self._subscriptions):
            sub._deliver(stored)
        return stored

    # ------------------------------------------------------------------
    # 订阅：回调推送
    # ------------------------------------------------------------------

    def subscribe(
        self,
        handler: Callable[[Event], None],
        *,
        kinds: Iterable[EventKind] | None = None,
    ) -> Subscription:
        """登记一个回调订阅者（同步就地推送），返回句柄。

        `kinds=None` 收全部种类；给一组 `EventKind` 只收这些种类（空集 = 什么都不收）。
        同一函数可登记多次，各是一条独立订阅。派发按登记时的快照遍历：某条回调把
        另一个订阅 `close()` 掉，后者从本条事件起就收不到；派发中新登记的订阅者从
        下一条事件起才收。
        """
        if not callable(handler):
            raise TypeError("handler 必须是可调用对象")
        kind_set: frozenset[EventKind] | None
        if kinds is None:
            kind_set = None
        else:
            kind_set = frozenset(kinds)
            for kind in kind_set:
                if not isinstance(kind, EventKind):
                    raise TypeError(f"kinds 只接受 EventKind，收到 {kind!r}")
        sub = Subscription(self, handler, kind_set)
        self._subscriptions.append(sub)
        return sub

    # ------------------------------------------------------------------
    # 订阅：游标拉取 / 重放
    # ------------------------------------------------------------------

    def events_since(self, seq: int, *, limit: int | None = None) -> tuple[Event, ...]:
        """游标拉取：取序号**大于** `seq` 的已保留事件（按序号升序的元组）。

        已被挤掉的更早事件不会出现；缺口用 `missed_since(seq)` 或「首条序号是否等于
        seq + 1」判断。`limit` 给则最多取这么多条（None = 不限；0 = 空）。
        """
        self._check_non_negative(seq, "seq")
        self._check_limit(limit)
        out: list[Event] = []
        for event in self._ring:
            if limit is not None and len(out) >= limit:
                break
            if event.seq > seq:
                out.append(event)
        return tuple(out)

    def missed_since(self, seq: int) -> int:
        """序号大于 `seq` 的已发布事件里，已被环挤掉（不在环里）的条数。0 = 没漏。"""
        self._check_non_negative(seq, "seq")
        last_issued = self._next_seq - 1
        if seq >= last_issued:
            return 0
        retained = sum(1 for event in self._ring if event.seq > seq)
        return last_issued - seq - retained

    def replay(self, from_seq: int = 0, *, limit: int | None = None) -> tuple[Event, ...]:
        """按序号重放：取序号大于 `from_seq` 的已保留事件（等价 `events_since`）。

        `from_seq=0` 取环里保留的全部。若 `from_seq` 之后有事件已被挤掉，返回序列会
        跳号——丢弃量用 `missed_since(from_seq)` 取确数，不静默假装完整。
        """
        return self.events_since(from_seq, limit=limit)

    def cursor(self, *, at: int | None = None) -> Cursor:
        """造一个游标起点：`at=None` 从当前最新之后开始（只收今后的事件）；`at=N` 从 N 之后。"""
        if at is None:
            return Cursor(self._next_seq - 1)
        self._check_non_negative(at, "at")
        return Cursor(at)

    def pull(self, cursor: Cursor, *, limit: int | None = None) -> tuple[Event, ...]:
        """从游标处拉取新事件并推进游标；返回空元组表示没有新的（游标不动）。"""
        if not isinstance(cursor, Cursor):
            raise TypeError(f"pull 只接受 Cursor，收到 {type(cursor).__name__}")
        events = self.events_since(cursor.last_seq, limit=limit)
        if events:
            cursor.last_seq = events[-1].seq
        return events

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _stamp_ts_ns(self) -> int:
        ts = self._clock()
        if isinstance(ts, bool) or not isinstance(ts, int) or ts < 0:
            raise ValueError(f"clock 必须返回非负整数（纳秒），收到 {ts!r}")
        if self._last_ts_ns is not None and ts < self._last_ts_ns:
            ts = self._last_ts_ns
        self._last_ts_ns = ts
        return ts

    def _remove_subscription(self, sub: Subscription) -> None:
        try:
            self._subscriptions.remove(sub)
        except ValueError:
            pass

    def _note_delivery(self) -> None:
        self._delivered += 1

    def _note_handler_error(self, exc: Exception) -> None:
        self._handler_errors += 1
        self._last_error = f"{type(exc).__name__}: {exc}"

    @staticmethod
    def _check_non_negative(value: int, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} 必须是非负整数，收到 {value!r}")

    @staticmethod
    def _check_limit(limit: int | None) -> None:
        if limit is None:
            return
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"limit 必须是 None 或非负整数，收到 {limit!r}")
