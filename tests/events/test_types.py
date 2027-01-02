"""事件模型用例：不可变、字段校验、枚举与发射点登记表自洽。

只 import `flagmemory.events` 本包与标准库：叶子包不该为了测自己把池拉进来。
"""

from __future__ import annotations

import dataclasses
import re

import pytest

from flagmemory.events import (
    ABNORMAL_KINDS,
    EMITTER_PLAN,
    RECOVERABLE_KINDS,
    Event,
    EventKind,
    Trigger,
)

SNAKE_CASE = re.compile(r"^[a-z][a-z0-9_]*$")


def _event(**overrides) -> Event:
    """造一条最小的合法事件（字段按需覆盖）。"""
    fields: dict = dict(kind=EventKind.RELEASED, source="pool", object_id=7)
    fields.update(overrides)
    return Event(**fields)


# ======================================================================
# 断言 1：事件不可变（改字段报错）
# ======================================================================


class TestEventImmutability:
    def test_事件不可变_改字段报错(self):
        event = _event()
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.seq = 99  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.kind = EventKind.OBJECT_HIT  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            event.reason = "改一下"  # type: ignore[misc]
        assert event.seq == 0 and event.kind is EventKind.RELEASED and event.reason == ""

    def test_事件不可变_删字段也报错(self):
        event = _event()
        with pytest.raises(dataclasses.FrozenInstanceError):
            del event.seq  # type: ignore[misc]

    def test_事件无实例字典_slots挡住动态加字段(self):
        event = _event()
        assert not hasattr(event, "__dict__")
        with pytest.raises((AttributeError, dataclasses.FrozenInstanceError)):
            event.品牌 = "x"  # type: ignore[attr-defined]

    def test_replace生成新事件_原事件原样不动(self):
        event = _event(seq=3, ts_ns=10)
        changed = dataclasses.replace(event, seq=4, ts_ns=11)
        assert (event.seq, event.ts_ns) == (3, 10)
        assert (changed.seq, changed.ts_ns) == (4, 11)
        assert changed is not event and changed.kind is event.kind

    def test_事件可哈希可比较(self):
        first = _event(seq=1, ts_ns=5)
        twin = _event(seq=1, ts_ns=5)
        other = _event(seq=2, ts_ns=5)
        assert first == twin and hash(first) == hash(twin)
        assert first != other
        assert {first: "a"}[twin] == "a"
        assert other not in {first: "a"}
        assert len({first, twin}) == 1


# ======================================================================
# 字段校验与默认值
# ======================================================================


class TestEventValidation:
    def test_缺省字段如实置空(self):
        event = _event()
        assert event.seq == 0 and event.ts_ns == 0
        assert event.storage_id is None and event.request_id is None
        assert event.tier is None and event.trigger is None and event.reason == ""
        assert event.nbytes is None and event.tier_bytes is None
        assert event.purpose is None and event.stream_id is None and event.owner_id is None
        assert event.parent_event_id is None
        assert event.abnormal is False and event.recoverable is False
        assert event.release_latency_ns is None and event.error is None

    def test_kind必须是枚举(self):
        with pytest.raises(TypeError):
            _event(kind="released")

    def test_source必须是非空字符串(self):
        for bad in ("", "   ", None, 3):
            with pytest.raises(ValueError):
                _event(source=bad)

    def test_trigger必须是枚举或None(self):
        with pytest.raises(TypeError):
            _event(trigger="reuse")
        assert _event(trigger=Trigger.REUSE).trigger is Trigger.REUSE
        assert _event(trigger=None).trigger is None

    def test_序号与时间戳必须非负整数(self):
        with pytest.raises(ValueError):
            _event(seq=-1)
        with pytest.raises(ValueError):
            _event(ts_ns=-1)
        with pytest.raises(ValueError):
            _event(seq=True)

    def test_字节数与释放延迟必须非负整数或None(self):
        for name in ("nbytes", "tier_bytes", "release_latency_ns"):
            with pytest.raises(ValueError):
                _event(**{name: -1})
            assert getattr(_event(**{name: 0}), name) == 0
            assert getattr(_event(**{name: None}), name) is None

    def test_可恢复种类必须可恢复且非异常(self):
        """ADR-0057 §3.6：屏障超时与异步确认超时是可恢复态，不是异常。"""
        assert RECOVERABLE_KINDS == frozenset(
            {EventKind.RELEASE_DEFERRED, EventKind.TRANSFER_TIMED_OUT}
        )
        for kind in RECOVERABLE_KINDS:
            ok = _event(kind=kind, recoverable=True, abnormal=False)
            assert ok.recoverable is True and ok.abnormal is False
            with pytest.raises(ValueError):
                _event(kind=kind, recoverable=False, abnormal=False)
            with pytest.raises(ValueError):
                _event(kind=kind, recoverable=False, abnormal=True)
            with pytest.raises(ValueError):
                _event(kind=kind, recoverable=True, abnormal=True)

    def test_异常种类必须标异常(self):
        assert ABNORMAL_KINDS == frozenset(
            {EventKind.RECYCLE_ABNORMAL, EventKind.TRANSFER_FAILED}
        )
        for kind in ABNORMAL_KINDS:
            ok = _event(kind=kind, abnormal=True, error="RuntimeError: 底座释放报错")
            assert ok.abnormal is True and ok.recoverable is False
            with pytest.raises(ValueError):
                _event(kind=kind, abnormal=False)
            with pytest.raises(ValueError):
                _event(kind=kind, abnormal=False, recoverable=True)


# ======================================================================
# 枚举与发射点登记表
# ======================================================================


class TestEnums:
    def test_事件种类取值唯一且为小写蛇形(self):
        values = [kind.value for kind in EventKind]
        assert len(values) == len(set(values)) == len(EventKind)
        assert all(SNAKE_CASE.match(value) for value in values)
        assert all(isinstance(kind, str) for kind in EventKind)   # str 枚举，便于后续序列化

    def test_合同要承载的事件分类都在枚举里(self):
        """创建／命中／失效／淘汰／升降级、释放受理与归还与延后、仲裁广播、异常回收。"""
        expected = {
            "OBJECT_CREATED",
            "OBJECT_HIT",
            "OBJECT_INVALIDATED",
            "OBJECT_EVICTED",
            "OBJECT_PROMOTED",
            "OBJECT_DEMOTED",
            "RELEASE_REQUESTED",
            "RELEASED",
            "RELEASE_DEFERRED",
            "RECLAIM_COMMAND",
            "RECYCLE_ABNORMAL",
            "TRANSFER_STARTED",
            "TRANSFER_CONFIRMED",
            "TRANSFER_FAILED",
            "TRANSFER_TIMED_OUT",
            "COMPACT_ACTION",
        }
        assert expected <= {kind.name for kind in EventKind}

    def test_三类释放触发的枚举位立着_但没有发射点(self):
        for trigger in (Trigger.REFCOUNT_ZERO, Trigger.REQUEST_COMPLETE, Trigger.POLICY_RECLAIM):
            assert isinstance(trigger, Trigger)
            assert Trigger(trigger.value) is trigger
        # 触发原因一个都不在发射点表里（表按事件种类登记）——今天没有任何生产路径产出
        assert all(isinstance(key, EventKind) for key in EMITTER_PLAN)
        assert EMITTER_PLAN[EventKind.RELEASED].startswith("第二批")
        assert "REFCOUNT" not in " ".join(EMITTER_PLAN.values()).upper()

    def test_触发原因取值唯一且为小写蛇形(self):
        values = [trigger.value for trigger in Trigger]
        assert len(values) == len(set(values)) == len(Trigger)
        assert all(SNAKE_CASE.match(value) for value in values)

    def test_发射点登记表逐条覆盖全部事件种类(self):
        assert set(EMITTER_PLAN) == set(EventKind)
        for kind, plan in EMITTER_PLAN.items():
            assert isinstance(plan, str) and plan.strip(), f"{kind.value} 没有登记发射归属"
            assert plan.startswith(("第二批", "第三批", "未定", "预留")), (
                f"{kind.value} 的发射归属写法不合口径：{plan!r}"
            )

    def test_发射点登记表如实区分没有发射路径的项(self):
        """枚举齐了不等于能力齐：今天没有路径的必须写「未定」／「预留」。"""
        assert EMITTER_PLAN[EventKind.OBJECT_INVALIDATED].startswith("未定")
        assert EMITTER_PLAN[EventKind.OBJECT_DEMOTED].startswith("未定")
        assert EMITTER_PLAN[EventKind.EVIDENCE_LOST].startswith("预留")
        assert "不发射" in EMITTER_PLAN[EventKind.EVIDENCE_LOST]

    def test_发射点登记表只读(self):
        with pytest.raises(TypeError):
            EMITTER_PLAN[EventKind.RELEASED] = "第二批"  # type: ignore[index]
