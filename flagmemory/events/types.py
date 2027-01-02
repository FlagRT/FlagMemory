"""事件模型：事件种类、触发原因与不可变事件记录（`flagmemory.events` 叶子包）。

本文件只用标准库，不依赖 `flagmemory` 的任何其他子包：池、分层存储管理器与装配层都
只**向下**依赖它，彼此仍不互相依赖（ADR-0057 §3.2）。

**本批（第一批）只有数据与枚举，没有任何发射点。** 枚举立齐不等于能力齐：今天仓里
没有一处代码产出这些事件。`EMITTER_PLAN` 逐条登记了每种事件拟由哪一批发射（第二批·
池 / 第三批·分层管理器与装配层），或今天根本没有发射路径（`未定`）。合同里依赖别的
线的子要求（引用归零刚性释放、请求完成批量释放、柔性淘汰策略、多专项模块订阅、与
监控方向对接）本批一律不覆盖，不得拿本包的枚举充抵。

字段口径：
- `seq` 与 `ts_ns` 由总线在发布时写入，调用方填的值被覆盖（见 `bus.py`）。
- `ts_ns` 取 `time.monotonic_ns()`（同进程单调钟，纳秒整数），不承诺跨进程可比。
- `tier` / `purpose` 是**字符串**（传各自枚举的取值文本），刻意不依赖池或管理器的
  枚举——否则池依赖本包、本包又依赖池，成环。
- `source` 是发布方标识字符串：`pool` / `tiering` / `assembly`，可扩展。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Mapping

__all__ = [
    "ABNORMAL_KINDS",
    "EMITTER_PLAN",
    "RECOVERABLE_KINDS",
    "Event",
    "EventKind",
    "Trigger",
]


# ======================================================================
# 枚举
# ======================================================================


class EventKind(str, Enum):
    """事件种类全集（照合同第 72 条细分句归类；**今天全部没有发射点**）。

    分五组：缓存生命周期（创建／命中／失效／淘汰／升降级）、按需释放（受理／归还／
    延后）、搬运（发起／确认／失败／超时）、仲裁指令、异常回收。另有两个登记项：
    级三缺失丢弃（策略性，非异常）与证据丢失（预留，不发射）。

    两点分寸：
    - 「监控反馈六关键点」里的**碎片率是采样指标**（没有状态迁移），本枚举不为它设
      事件种类；「分配／命中／释放／淘汰」由本枚举承接，「卸载」对应搬运系列。
    - 枚举只说明「标识在这」，不说明「发得出来」——逐条见 `EMITTER_PLAN`。
    """

    # —— 缓存生命周期 ——
    OBJECT_CREATED = "object_created"                  # 创建：向底座取块成功（池）
    OBJECT_HIT = "object_hit"                          # 命中：复用既有块（池）
    OBJECT_INVALIDATED = "object_invalidated"          # 失效；池无独立失效入口，由释放／淘汰覆盖
    OBJECT_EVICTED = "object_evicted"                  # 淘汰：换出到主机内存（分层管理器）
    OBJECT_PROMOTED = "object_promoted"                # 升降级·升级：换回设备显存（分层管理器）
    OBJECT_DEMOTED = "object_demoted"                  # 升降级·降级驻留；级三未实现，今天无此路径
    OBJECT_DROPPED_TIER3_MISSING = "object_dropped_tier3_missing"  # 级三缺失丢弃（策略性，非异常）

    # —— 按需释放 ——
    RELEASE_REQUESTED = "release_requested"            # 释放受理：生命周期结束、进入待回收（延迟计时起点）
    RELEASED = "released"                              # 实际归还：转可复用或交回底座（带释放延迟）
    RELEASE_DEFERRED = "release_deferred"              # 释放延后：屏障未确认／超时（可恢复，不是异常）

    # —— 搬运 ——
    TRANSFER_STARTED = "transfer_started"              # 搬运发起（异步轨）
    TRANSFER_CONFIRMED = "transfer_confirmed"          # 搬运确认
    TRANSFER_FAILED = "transfer_failed"                # 搬运失败（异常）
    TRANSFER_TIMED_OUT = "transfer_timed_out"          # 搬运确认超时（可恢复，不是异常）

    # —— 仲裁指令 ——
    RECLAIM_COMMAND = "reclaim_command"                # 压力回收指令：仲裁器经总线广播
    ARBITRATION_DECISION = "arbitration_decision"      # 仲裁判定（可选）

    # —— 整理 ——
    COMPACT_ACTION = "compact_action"                  # 碎片整理动作：池内逐块交回与装配层整理动作

    # —— 异常回收 ——
    RECYCLE_ABNORMAL = "recycle_abnormal"              # 异常回收：隔离、底座释放报错、搬运失败等

    # —— 预留 ——
    EVIDENCE_LOST = "evidence_lost"                    # 预留，不发射：环溢出只记 BusStats.dropped 与序号缺口


class Trigger(str, Enum):
    """事件触发原因（为什么发生）。今天没有一个能在生产路径产出——本批无发射点。

    三类合同要求的释放触发都在这里立了枚举，但**只有枚举**：
    - `REFCOUNT_ZERO` 引用归零刚性释放：今天没有引用计数（依赖另一条线的计数，本线不造）；
    - `REQUEST_COMPLETE` 请求完成批量释放：池现有接口没有请求标识，上游也还没给；
    - `POLICY_RECLAIM` / `PRESSURE_RECLAIM` 淘汰策略柔性释放：今天只有按用途的回收顺序
      与压力回收，没有热度／服务等级加权的策略（不在本线）。
    """

    LIFECYCLE_END = "lifecycle_end"        # 调用方归还声明（生命周期结束）
    REFCOUNT_ZERO = "refcount_zero"        # 引用归零刚性释放（今天无计数可用）
    REQUEST_COMPLETE = "request_complete"  # 请求完成批量释放（今天无请求标识可用）
    POLICY_RECLAIM = "policy_reclaim"      # 淘汰策略／压力柔性释放
    PRESSURE_RECLAIM = "pressure_reclaim"  # 压力触发的柔性回收
    ALLOCATION = "allocation"              # 分配取块
    REUSE = "reuse"                        # 复用命中
    TIDY = "tidy"                          # 碎片整理交回
    BARRIER_TIMEOUT = "barrier_timeout"    # 屏障未确认（可恢复态）
    BACKEND_ERROR = "backend_error"        # 底座释放报错
    OWNERSHIP_ERROR = "ownership_error"    # 归属校验失败
    SUSPENSION = "suspension"              # 抖动抑制拒绝（冷却／最小驻留／预算闸／退避）


#: 按定义只可能是「可恢复、非异常」的种类（ADR-0057 §3.6：可恢复态不得报成异常）。
RECOVERABLE_KINDS: frozenset[EventKind] = frozenset(
    {EventKind.RELEASE_DEFERRED, EventKind.TRANSFER_TIMED_OUT}
)

#: 按定义必须标 `abnormal=True` 的种类（合同「异常回收事件单独标记」）。
ABNORMAL_KINDS: frozenset[EventKind] = frozenset(
    {EventKind.RECYCLE_ABNORMAL, EventKind.TRANSFER_FAILED}
)


#: 发射点归属表：每种事件拟由哪一批、哪一层在哪一步发射，或今天根本没有发射路径。
#:
#: 只读（映射代理）；单测逐条核对它覆盖全部 `EventKind`，值里不许出现「已发射」字样。
#: 「第二批」「第三批」要动禁区（池、分层管理器），须报批后另行开工，本批一行未动。
EMITTER_PLAN: Mapping[EventKind, str] = MappingProxyType(
    {
        EventKind.OBJECT_CREATED: "第二批·池：alloc_on_stream 取块成功",
        EventKind.OBJECT_HIT: "第二批·池：alloc_on_stream 复用命中",
        EventKind.OBJECT_INVALIDATED: "未定：池没有独立失效入口，失效由释放／淘汰覆盖，今天无发射点",
        EventKind.OBJECT_EVICTED: "第三批·分层管理器：evict / evict_async 淘汰换出成功",
        EventKind.OBJECT_PROMOTED: "第三批·分层管理器：promote / promote_async 换入成功",
        EventKind.OBJECT_DEMOTED: "未定：级三未实现，今天没有降级驻留路径",
        EventKind.OBJECT_DROPPED_TIER3_MISSING: "第三批·分层管理器：apply_r13_disposition 级三缺失丢弃",
        EventKind.RELEASE_REQUESTED: "第二批·池：free_block 受理、转入待回收（释放延迟起点）",
        EventKind.RELEASED: "第二批·池：drain_stream 放行转可复用，或 reclaim / compact / destroy 交回底座成功",
        EventKind.RELEASE_DEFERRED: "第二批·池：drain_stream 屏障未确认或超时（recoverable=True）",
        EventKind.TRANSFER_STARTED: "第三批·分层管理器：evict_async / promote_async 发起",
        EventKind.TRANSFER_CONFIRMED: "第三批·分层管理器：poll_transfers 确认与同步轨确认",
        EventKind.TRANSFER_FAILED: "第三批·分层管理器：搬运发起抛错或确认失败（abnormal=True）",
        EventKind.TRANSFER_TIMED_OUT: "第三批·分层管理器：poll_transfers 轮询超时（recoverable=True）",
        EventKind.RECLAIM_COMMAND: "第三批·装配层：BudgetArbiter.arbitrate 超支时广播",
        EventKind.ARBITRATION_DECISION: "第三批·装配层：BudgetArbiter 仲裁判定（可选）",
        EventKind.COMPACT_ACTION: "第二批·池：compact 逐块交回；第三批·装配层：FragmentationController.compact",
        EventKind.RECYCLE_ABNORMAL: "第二批·池：隔离各路径；第三批·分层管理器：搬运失败（abnormal=True）",
        EventKind.EVIDENCE_LOST: "预留，不发射：环溢出只记 BusStats.dropped 与序号缺口，补发一条会再挤掉一条",
    }
)


# ======================================================================
# 事件记录
# ======================================================================


@dataclass(frozen=True, slots=True)
class Event:
    """一条不可变的事件记录（`frozen=True, slots=True`：改字段报错、无 `__dict__`）。

    字段逐个说明（按声明顺序）：

    - `kind`：事件种类，`EventKind` 成员。
    - `source`：发布方标识字符串（`pool` / `tiering` / `assembly`，可扩展），非空。
    - `seq`：总线内序号，从 1 起严格连续递增、永不复用；**由总线在发布时写入**，调用方
      填的值会被覆盖（构造时留默认 0 即可）。
    - `ts_ns`：发布时刻的单调时钟读数（纳秒整数 `time.monotonic_ns()`）；**由总线写入**，
      同一总线内保证不降；调用方填的值被覆盖。
    - `object_id`：事件主体的对象标识——池里是块标识，分层里是条目或搬运标识，指令类
      事件可为 None。
    - `storage_id`：底座侧身份（同一底座块换了租约标识也不变）；不适用时 None。
    - `request_id`：上游请求关联标识；**今天没有上游提供，一律 None**。为「请求完成
      批量释放」与「跨请求因果链」预留字段，不得假装已有。
    - `tier`：所在层级，字符串（如「级一·设备显存」）；不依赖分层枚举。
    - `trigger`：触发原因，`Trigger` 成员；没有合适原因时为 None。
    - `reason`：人话原因说明（归因走 `trigger`，这里是可读文字）；默认空串。
    - `nbytes`：本事件涉及的字节数（释放量／搬运量）；不适用时 None。
    - `tier_bytes`：该块的档位字节数（池的基档粒度）；不适用时 None。
    - `purpose`：用途标签的取值文本（字符串，不依赖池的枚举）；不适用时 None。
    - `stream_id`：流标识（池的流号）；不适用时 None。
    - `owner_id`：持有者标识（池的句柄号／租约持有者）；不适用时 None。
    - `parent_event_id`：因果父事件序号（例如 `RELEASED` 指向同块的
      `RELEASE_REQUESTED`）；无父时为 None。
    - `abnormal`：是否异常回收／异常失败（合同「异常回收事件单独标记」）。
    - `recoverable`：是否可恢复态（屏障／确认超时类）。**可恢复态不得报成异常**
      （ADR-0057 §3.6）：`RECOVERABLE_KINDS` 里的种类必须 `recoverable=True` 且
      `abnormal=False`，`ABNORMAL_KINDS` 里的种类必须 `abnormal=True`，构造时校验。
    - `release_latency_ns`：释放延迟（纳秒）＝生命周期结束（释放受理）到实际归还；
      只在 `RELEASED` 事件上带，其余为 None。
    - `error`：错误摘要（异常类名与消息）；无错时 None。
    """

    kind: EventKind
    source: str
    seq: int = 0
    ts_ns: int = 0
    object_id: int | str | None = None
    storage_id: int | None = None
    request_id: str | None = None
    tier: str | None = None
    trigger: Trigger | None = None
    reason: str = ""
    nbytes: int | None = None
    tier_bytes: int | None = None
    purpose: str | None = None
    stream_id: int | None = None
    owner_id: int | None = None
    parent_event_id: int | None = None
    abnormal: bool = False
    recoverable: bool = False
    release_latency_ns: int | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, EventKind):
            raise TypeError(f"kind 必须是 EventKind，收到 {type(self.kind).__name__}")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source 必须是非空字符串（发布方标识，如 pool / tiering / assembly）")
        if self.trigger is not None and not isinstance(self.trigger, Trigger):
            raise TypeError(f"trigger 必须是 Trigger 或 None，收到 {type(self.trigger).__name__}")
        for name in ("seq", "ts_ns"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} 必须是非负整数，收到 {value!r}")
        for name in ("nbytes", "tier_bytes", "release_latency_ns"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} 必须是 None 或非负整数，收到 {value!r}")
        if self.kind in RECOVERABLE_KINDS and (not self.recoverable or self.abnormal):
            raise ValueError(
                f"{self.kind.value} 是可恢复态：必须 recoverable=True 且 abnormal=False"
                "（ADR-0057 §3.6 可恢复态不得报成异常）"
            )
        if self.kind in ABNORMAL_KINDS and not self.abnormal:
            raise ValueError(f"{self.kind.value} 是异常事件：必须标 abnormal=True")
