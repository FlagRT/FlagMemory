"""事件总线语义用例：默认关闭、序号与缺口、两种订阅、订阅者异常隔离、重放。

只 import `flagmemory.events` 本包与标准库；不连真卡、不依赖池／分层管理器／装配层。
"""

from __future__ import annotations

import dataclasses
import itertools

import pytest

from flagmemory.events import (
    BusStats,
    Cursor,
    Event,
    EventBus,
    EventKind,
    Subscription,
)

_IDS = itertools.count(1)


def _event(kind: EventKind = EventKind.RELEASED, **overrides) -> Event:
    """造一条合法事件（object_id 自增，便于分辨）。"""
    fields: dict = dict(kind=kind, source="pool", object_id=next(_IDS))
    fields.update(overrides)
    return Event(**fields)


def _seqs(events) -> list[int]:
    return [event.seq for event in events]


# ======================================================================
# 默认关闭
# ======================================================================


class TestDefaults:
    def test_默认关闭_不显式打开就是关的(self):
        bus = EventBus()
        assert bus.enabled is False
        assert bus.stats.enabled is False
        assert bus.capacity == 1024
        with pytest.raises(ValueError):
            EventBus(enabled=True, capacity=0)

    def test_总线关闭时发布是空操作_无副作用无异常(self):
        """断言 5：默认（未显式打开）时 publish 返回 None，不分配序号、不动任何计数。"""
        bus = EventBus()   # 不传 enabled → 关
        seen: list[Event] = []
        bus.subscribe(seen.append)
        before = bus.stats

        results = [bus.publish(_event()) for _ in range(50)]

        assert results == [None] * 50           # 不抛异常、不给事件
        assert seen == []                        # 订阅者不被调用
        assert bus.stats == before               # 计数一个字都没动
        assert bus.stats.published == 0
        assert bus.stats.dropped == 0
        assert bus.stats.delivered == 0
        assert bus.stats.handler_errors == 0
        assert bus.stats.next_seq == 1           # 序号也没消耗
        assert bus.stats.oldest_seq is None
        assert bus.replay() == () and bus.events_since(0) == ()
        assert bus.missed_since(0) == 0

    def test_关闭时订阅者抛错也不被调用_不记错(self):
        bus = EventBus()

        def bad(event: Event) -> None:
            raise AssertionError("关闭的总线不该调用订阅者")

        bus.subscribe(bad)
        assert bus.publish(_event()) is None
        assert bus.stats.handler_errors == 0

    def test_打开后第一步从序号1起(self):
        bus = EventBus(enabled=True)
        stored = bus.publish(_event())
        assert stored is not None and stored.seq == 1
        assert bus.stats.next_seq == 2


# ======================================================================
# 断言 2：序号连续 / 环满丢最旧并计丢量 / 缺口可检出
# ======================================================================


class TestSequence:
    def test_序号严格连续_首条为1(self):
        bus = EventBus(enabled=True)
        published = [bus.publish(_event()) for _ in range(6)]
        assert _seqs(published) == [1, 2, 3, 4, 5, 6]
        assert _seqs(bus.replay()) == [1, 2, 3, 4, 5, 6]
        assert bus.stats.published == 6
        assert bus.stats.next_seq == 7
        assert bus.stats.oldest_seq == 1

    def test_时间戳单调不降_时钟倒流被夹平(self):
        ticks = iter([10, 5, 12, 12, 3])
        bus = EventBus(enabled=True, clock=lambda: next(ticks))
        stamps = [bus.publish(_event()).ts_ns for _ in range(5)]
        assert stamps == [10, 10, 12, 12, 12]

    def test_发布返回带序号与时间戳的那一条_入参原样不改(self):
        bus = EventBus(enabled=True, clock=lambda: 100)
        draft = Event(kind=EventKind.OBJECT_HIT, source="pool", object_id=1, seq=777, ts_ns=888)
        stored = bus.publish(draft)
        assert stored is not None and stored is not draft
        assert stored.seq == 1 and stored.ts_ns == 100
        assert draft.seq == 777 and draft.ts_ns == 888       # 不可变，入参不被改写
        assert stored.kind is EventKind.OBJECT_HIT and stored.object_id == 1


class TestRingAndGap:
    def test_环未满不丢(self):
        bus = EventBus(enabled=True, capacity=3)
        for _ in range(3):
            bus.publish(_event())
        assert bus.stats.dropped == 0
        assert _seqs(bus.replay()) == [1, 2, 3]

    def test_环满丢最旧_丢弃计数正确(self):
        bus = EventBus(enabled=True, capacity=3)
        published = [bus.publish(_event()) for _ in range(5)]
        assert _seqs(published) == [1, 2, 3, 4, 5]           # 每条都拿到自己的序号
        assert _seqs(bus.replay()) == [3, 4, 5]              # 1、2 被挤掉
        assert bus.stats.dropped == 2                        # 丢了多少可查
        assert bus.stats.published == 5
        assert bus.stats.oldest_seq == 3
        assert bus.stats.next_seq == 6

    def test_序号缺口可检出(self):
        bus = EventBus(enabled=True, capacity=3)
        for _ in range(5):
            bus.publish(_event())
        kept = bus.events_since(0)
        assert kept[0].seq == 3                              # 首条保留序号 3 ≠ 1 → 跳号肉眼可见
        assert bus.missed_since(0) == 2                      # 确数：漏了 2 条
        assert bus.missed_since(1) == 1
        assert bus.missed_since(2) == 0
        assert bus.missed_since(5) == 0
        # 订阅方按 seq 连续性自查：有缺口时 next != last + 1
        last = 0
        gaps = []
        for event in kept:
            if event.seq != last + 1:
                gaps.append((last, event.seq))
            last = event.seq
        assert gaps == [(0, 3)]

    def test_缺口只由丢弃造成_丢一条记一条(self):
        bus = EventBus(enabled=True, capacity=2)
        for _ in range(2):
            bus.publish(_event())
        assert bus.missed_since(0) == 0
        bus.publish(_event())
        assert bus.stats.dropped == 1
        assert bus.missed_since(0) == 1
        assert _seqs(bus.replay()) == [2, 3]

    def test_环满不阻塞_发布不抛不堵(self):
        bus = EventBus(enabled=True, capacity=2)
        received = []
        bus.subscribe(received.append)
        for _ in range(2000):
            bus.publish(_event())
        assert bus.stats.published == 2000
        assert bus.stats.dropped == 1998
        assert _seqs(bus.replay()) == [1999, 2000]
        # 投递照常发生在发布当时（不是靠环里还剩什么）
        assert _seqs(received) == list(range(1, 2001))


# ======================================================================
# 断言 3：游标拉取与回调推送两条路拿到同一批事件
# ======================================================================


class TestTwoSubscriptionPaths:
    def test_游标拉取与回调推送拿到同一批事件(self):
        bus = EventBus(enabled=True, capacity=16)
        pushed: list[Event] = []
        with bus.subscribe(pushed.append):
            cursor = bus.cursor(at=0)
            published = [bus.publish(_event()) for _ in range(4)]
        pulled = bus.pull(cursor)
        assert _seqs(pushed) == [1, 2, 3, 4]
        assert pulled == tuple(pushed) == tuple(published)
        assert cursor.last_seq == 4

    def test_游标默认只收今后的事件_不补历史(self):
        bus = EventBus(enabled=True)
        bus.publish(_event())
        bus.publish(_event())
        cursor = bus.cursor()
        assert isinstance(cursor, Cursor) and cursor.last_seq == 2
        bus.publish(_event())
        assert _seqs(bus.pull(cursor)) == [3]
        assert bus.pull(cursor) == ()                        # 没有新的就是空，游标不动
        assert cursor.last_seq == 3

    def test_游标分次拉取_limit截断后接着上次(self):
        bus = EventBus(enabled=True)
        for _ in range(5):
            bus.publish(_event())
        cursor = bus.cursor(at=0)
        assert _seqs(bus.pull(cursor, limit=2)) == [1, 2]
        assert _seqs(bus.pull(cursor, limit=2)) == [3, 4]
        assert _seqs(bus.pull(cursor)) == [5]
        assert bus.pull(cursor) == ()
        assert cursor.last_seq == 5

    def test_回调推送当场收全_游标只看到环里剩下的_缺口可检出(self):
        bus = EventBus(enabled=True, capacity=3)
        cursor = bus.cursor(at=0)
        pushed: list[int] = []
        bus.subscribe(lambda e: pushed.append(e.seq))
        for _ in range(5):
            bus.publish(_event())
        pulled = bus.pull(cursor)
        assert pushed == [1, 2, 3, 4, 5]                     # 推送在发布当时就地投递，一条不缺
        assert _seqs(pulled) == [3, 4, 5]                    # 游标只读到环里还留着的
        assert pulled[0].seq != 0 + 1                        # 游标方一眼看出跳号
        assert bus.missed_since(0) == 2                      # 确数：漏了 2 条


class TestCallbackPush:
    def test_按种类过滤只收指定种类(self):
        bus = EventBus(enabled=True)
        got: list[EventKind] = []
        bus.subscribe(
            lambda e: got.append(e.kind),
            kinds=[EventKind.RELEASED, EventKind.RELEASE_REQUESTED],
        )
        bus.publish(_event(EventKind.OBJECT_CREATED))
        bus.publish(_event(EventKind.RELEASED))
        bus.publish(_event(EventKind.RELEASE_REQUESTED))
        bus.publish(_event(EventKind.OBJECT_HIT))
        assert got == [EventKind.RELEASED, EventKind.RELEASE_REQUESTED]

    def test_被过滤掉的不算投递次数(self):
        bus = EventBus(enabled=True)
        bus.subscribe(lambda e: None, kinds=[EventKind.OBJECT_HIT])
        bus.publish(_event(EventKind.RELEASED))
        assert bus.stats.delivered == 0
        bus.publish(_event(EventKind.OBJECT_HIT))
        assert bus.stats.delivered == 1

    def test_空种类集什么都不收(self):
        bus = EventBus(enabled=True)
        got: list[Event] = []
        bus.subscribe(got.append, kinds=[])
        bus.publish(_event())
        assert got == []

    def test_退订后不再收到_重复退订无副作用_上下文管理器(self):
        bus = EventBus(enabled=True)
        got: list[int] = []
        sub = bus.subscribe(got.append)
        assert isinstance(sub, Subscription) and sub.closed is False and sub.kinds is None
        assert bus.stats.subscribers == 1
        sub.close()
        sub.close()
        assert sub.closed is True and bus.stats.subscribers == 0
        bus.publish(_event())
        assert got == []
        with bus.subscribe(lambda e: got.append(e.seq)) as inner:
            assert bus.stats.subscribers == 1
            bus.publish(_event())
        assert inner.closed is True and bus.stats.subscribers == 0
        bus.publish(_event())
        assert got == [2]                                    # 只有托管中的那条收到（按 seq）

    def test_同一函数登记两次是两条独立订阅(self):
        bus = EventBus(enabled=True)
        got: list[int] = []
        first = bus.subscribe(lambda e: got.append(e.seq))
        bus.subscribe(lambda e: got.append(e.seq))
        assert bus.stats.subscribers == 2
        bus.publish(_event())
        assert got == [1, 1] and bus.stats.delivered == 2
        first.close()
        bus.publish(_event())
        assert got == [1, 1, 2] and bus.stats.subscribers == 1

    def test_派发中退订另一个订阅者_后者本条起不再收(self):
        bus = EventBus(enabled=True)
        got: list[int] = []
        holder: dict[str, Subscription] = {}

        def closer(event: Event) -> None:
            if event.seq == 1:
                holder["second"].close()

        bus.subscribe(closer)
        holder["second"] = bus.subscribe(lambda e: got.append(e.seq))
        bus.publish(_event())
        assert holder["second"].closed is True
        assert got == []                                     # 第 1 条派发到一半被关 → 本条就不收
        bus.publish(_event())
        assert got == []                                     # 已退订，后面也不收
        assert bus.stats.subscribers == 1                    # 只剩 closer

    def test_stats是快照_不可变_不随后续发布变化(self):
        bus = EventBus(enabled=True)
        before = bus.stats
        assert isinstance(before, BusStats)
        bus.publish(_event())
        assert before.published == 0 and bus.stats.published == 1
        assert before is not bus.stats
        with pytest.raises(dataclasses.FrozenInstanceError):
            before.published = 99  # type: ignore[misc]


# ======================================================================
# 断言 4：订阅者抛异常时发布正常返回、异常被计数、其余订阅者照收
# ======================================================================


class TestSubscriberFaultIsolation:
    def test_订阅者抛异常不打断发布_异常被计数_其余订阅者照收(self):
        bus = EventBus(enabled=True)
        got: list[int] = []
        bad_calls: list[int] = []

        def bad(event: Event) -> None:
            bad_calls.append(event.seq)
            raise RuntimeError("订阅者自己的 bug")

        bus.subscribe(bad)
        bus.subscribe(lambda e: got.append(e.seq))
        bus.subscribe(lambda e: None)

        first = bus.publish(_event())
        second = bus.publish(_event())

        assert first is not None and second is not None       # 发布调用正常返回
        assert (first.seq, second.seq) == (1, 2)
        assert bad_calls == [1, 2]                            # 坏订阅者每次都真的被调、每次都炸
        assert got == [1, 2]                                  # 后面的订阅者照常收到
        assert bus.stats.handler_errors == 2
        assert bus.stats.delivered == 6                       # 2 条 × 3 个订阅者，含炸的那次
        assert bus.stats.last_error == "RuntimeError: 订阅者自己的 bug"
        assert _seqs(bus.replay()) == [1, 2]                  # 事件照常入环

    def test_坏订阅者在前在后都一样(self):
        for bad_first in (True, False):
            bus = EventBus(enabled=True)
            got: list[int] = []

            def bad(event: Event) -> None:
                raise ValueError("炸")

            if bad_first:
                bus.subscribe(bad)
                bus.subscribe(lambda e: got.append(e.seq))
            else:
                bus.subscribe(lambda e: got.append(e.seq))
                bus.subscribe(bad)
            assert bus.publish(_event()) is not None
            assert got == [1], f"bad_first={bad_first}"
            assert bus.stats.handler_errors == 1

    def test_只有坏订阅者时发布也正常返回(self):
        bus = EventBus(enabled=True)

        def bad(event: Event) -> None:
            raise KeyError("只有我")

        bus.subscribe(bad)
        stored = bus.publish(_event())
        assert stored is not None and stored.seq == 1
        assert bus.stats.handler_errors == 1
        assert bus.stats.last_error == "KeyError: '只有我'"

    def test_种类过滤仍先生效_被过滤的不会记成错误(self):
        bus = EventBus(enabled=True)

        def bad(event: Event) -> None:
            raise RuntimeError("不该被调到")

        bus.subscribe(bad, kinds=[EventKind.OBJECT_HIT])
        bus.publish(_event(EventKind.RELEASED))
        assert bus.stats.handler_errors == 0 and bus.stats.delivered == 0

    def test_异常被隔离后总线可继续正常使用(self):
        bus = EventBus(enabled=True)

        def bad(event: Event) -> None:
            if event.seq == 1:
                raise RuntimeError("只炸第一条")

        bus.subscribe(bad)
        got: list[int] = []
        bus.subscribe(lambda e: got.append(e.seq))
        for _ in range(3):
            bus.publish(_event())
        assert bus.stats.handler_errors == 1
        assert got == [1, 2, 3]


# ======================================================================
# 断言 6：按序号重放能复现同一序列
# ======================================================================


class TestReplay:
    def test_按序号重放能复现同一序列(self):
        bus = EventBus(enabled=True, capacity=8)
        published = tuple(
            bus.publish(_event(kind=kind))
            for kind in (
                EventKind.OBJECT_CREATED,
                EventKind.OBJECT_HIT,
                EventKind.RELEASE_REQUESTED,
                EventKind.RELEASED,
            )
        )
        assert all(e is not None for e in published)
        assert bus.replay() == published                     # from_seq=0 取全部，逐字段相等
        assert bus.replay(from_seq=2) == published[2:]       # 大于 2 的：3、4
        assert bus.replay(from_seq=0, limit=2) == published[:2]
        assert bus.replay(from_seq=4) == ()

    def test_重放与游标拉取同一套大于语义(self):
        bus = EventBus(enabled=True)
        for _ in range(3):
            bus.publish(_event())
        cursor = bus.cursor(at=0)
        assert bus.replay(from_seq=0) == bus.events_since(0) == bus.pull(cursor)

    def test_重放跳号时用missed_since取丢了多少(self):
        bus = EventBus(enabled=True, capacity=3)
        for _ in range(5):
            bus.publish(_event())
        replayed = bus.replay(from_seq=0)
        assert _seqs(replayed) == [3, 4, 5]
        assert replayed[0].seq != 0 + 1
        assert bus.missed_since(0) == bus.stats.dropped == 2


# ======================================================================
# 重入（回调里再发布）
# ======================================================================


class TestReentrancy:
    def test_回调里再发布_内层拿更大序号_环按序号有序(self):
        bus = EventBus(enabled=True)
        seen: list[int] = []
        fired: list[bool] = []

        def handler(event: Event) -> None:
            seen.append(event.seq)
            if event.seq == 1 and not fired:
                fired.append(True)
                inner = bus.publish(_event(EventKind.OBJECT_HIT))
                assert inner is not None and inner.seq == 2

        bus.subscribe(handler)
        outer = bus.publish(_event())
        assert outer is not None and outer.seq == 1
        assert _seqs(bus.replay()) == [1, 2]
        assert seen == [1, 2]
        assert bus.stats.published == 2


# ======================================================================
# 参数校验
# ======================================================================


class TestArguments:
    def test_publish只接受Event(self):
        bus = EventBus(enabled=True)
        for bad in ({"kind": "released"}, None, "released", 3):
            with pytest.raises(TypeError):
                bus.publish(bad)  # type: ignore[arg-type]

    def test_clock必须可调用且返回非负整数(self):
        with pytest.raises(TypeError):
            EventBus(enabled=True, clock=123)  # type: ignore[arg-type]
        bus = EventBus(enabled=True, clock=lambda: -1)
        with pytest.raises(ValueError):
            bus.publish(_event())

    def test_kinds只接受EventKind(self):
        bus = EventBus(enabled=True)
        with pytest.raises(TypeError):
            bus.subscribe(lambda e: None, kinds=["released"])  # type: ignore[list-item]
        with pytest.raises(TypeError):
            bus.subscribe("not-callable")  # type: ignore[arg-type]

    def test_查询参数校验(self):
        bus = EventBus(enabled=True)
        for bad in (-1, True, "1"):
            with pytest.raises(ValueError):
                bus.events_since(bad)  # type: ignore[arg-type]
            with pytest.raises(ValueError):
                bus.missed_since(bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            bus.events_since(0, limit=-1)
        assert bus.events_since(0, limit=0) == ()
        other = EventBus(enabled=True)
        with pytest.raises(TypeError):
            other.pull("not-a-cursor")  # type: ignore[arg-type]
