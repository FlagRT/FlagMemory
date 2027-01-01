"""预算仲裁（按用途标签）：预算声明、超支判定、让位触发、回报对账与分配准入。

本模块把池的接口 13「预算视图」（`query_budget`）接成生产取数口，按分层存储设计
「判据 3 · 预算余量与负载类型」的口径与降级路径运行：

- 取数走 `pool.query_budget()`（池自统计），返回里保留它的 `source` 与
  `compressible_reading` 原文（`I-7`：可压余量的判读随负载类型变，不给裸数字）；
- 负载类型取池建池时的入参。取到「混合」（建池未明确给出）时按「生成式」最保守处理，
  不把可复用量当可放心压的余量（不压并发容量）；
- 聚合口不可用时由池自己报错，本模块不吞、不补假数；按用途的可复用字节池没有对外口，
  报告里如实记 `None` 并附降级说明（不是 0），不猜数。

**预算口径**：全局封顶与按用途封顶都按「池持有字节」计（`Watermark.pool_total` =
在用 + 可复用 + 待回收 + 隔离）。水位三区按占用率判读：观察（< `limit_at`）/ 限制
（≥ `limit_at` 且 < `reclaim_at`）/ 回收（≥ `reclaim_at`）。边界比较用精确分数做，
不经浮点乘除（刚好压线时判读是确定的）。

**让位次序**复用池既有的 `RECLAIM_ORDER`（临时工作区 → 激活 → KV 缓存）；权重、通信
缓冲、未声明永不让（`I-12`）。让位量一律按 `target_bytes` 精确给定，不用压力等级
（压力等级那条路管理器不读 `fraction`，且 `target_bytes is None` 时 `met_target` 恒真）。

**能动的范围**：池的回收只动 `可复用` 块的进程内释放 + 经建池回调触发的分层换出；
`在用` 块只能等持有者归还。不可回收标签超封顶的量单列 `unaddressable_over_bytes`，
不用回收冒充解决。

**不给空壳**：未声明预算策略的装配句柄 `.budget is None`（仲裁不启用，如实可查）；建
独立裁决器必须给 `BudgetPolicy`。未超支时 `arbitrate()` 不调池、`reclaim is None`、
`met_target is None`，不报成功（`I-10`：空操作不报成功）。

**长期归属**：池的 15 条对外接口面解冻时，本模块整块下沉 `flagmemory/pool/budget.py`
（由池在分配准入处直接执行、`query_budget` 增补上限 / 余量字段）；对外入口
（`BudgetPolicy` / `BudgetArbiter` / `create_budget_arbiter` 与 `report` / `arbitrate` /
`admit` 三个方法）与返回结构不变，调用方不用改。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Any

from ..pool import (
    BlockPool,
    DegradationNotice,
    InvalidArgument,
    RECLAIM_ORDER,
    ReclaimResult,
    Purpose,
    Watermark,
    WorkloadType,
)

__all__ = [
    "BudgetPolicy",
    "BudgetZone",
    "BudgetReport",
    "BudgetArbitrationReport",
    "AdmissionVerdict",
    "BudgetArbiter",
    "create_budget_arbiter",
]

#: 可回收（可被池的回收动）的用途标签集合：直接复用池的回收次序，不另造一套。
_RECLAIMABLE: frozenset[Purpose] = frozenset(RECLAIM_ORDER)


def _exact_ratio(value: Any, name: str) -> Fraction:
    """把 0..1 的比率转成精确分数（边界比较不经浮点乘除）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidArgument(f"{name} 必须是 0..1 的数，收到 {value!r}")
    if not math.isfinite(value):
        raise InvalidArgument(f"{name} 必须是有限数，收到 {value!r}")
    return Fraction(str(value))


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True)
class BudgetPolicy:
    """预算声明与配置面（唯一手写入口）：全局封顶 + 按用途封顶 + 水位三区边界。

    - `total_bytes`：全局封顶，口径同 `Watermark.pool_total`（在用 + 可复用 + 待回收 +
      隔离）；必须是正 int。
    - `per_purpose`：按用途标签封顶；未列出的标签只受 `total_bytes` 约束。值是
      非负 int（0 = 该标签不许有新分配）。键必须取自 `Purpose`。
    - `limit_at` / `reclaim_at`：水位「观察 / 限制 / 回收」三区的边界，按池持有字节
      占用率判读，须满足 `0 < limit_at < reclaim_at <= 1`（严格不等，避免三区塌成两区）。
    """

    total_bytes: int
    per_purpose: Mapping[Purpose, int] = field(default_factory=dict)
    limit_at: float = 0.85
    reclaim_at: float = 0.95

    def __post_init__(self) -> None:
        total = self.total_bytes
        if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
            raise InvalidArgument(
                f"total_bytes 必须是正 int（口径同 Watermark.pool_total），收到 {total!r}"
            )
        if not isinstance(self.per_purpose, Mapping):
            raise InvalidArgument(
                f"per_purpose 必须是 用途标签 → 非负 int 的映射，收到 {self.per_purpose!r}"
            )
        normalized: dict[Purpose, int] = {}
        for key, value in self.per_purpose.items():
            if not isinstance(key, Purpose):
                raise InvalidArgument(
                    f"per_purpose 的键必须取自 Purpose 枚举（六类），收到 {key!r}"
                )
            if not _is_nonneg_int(value):
                raise InvalidArgument(
                    f"per_purpose[{key.value}] 必须是非负 int，收到 {value!r}"
                )
            normalized[key] = value
        object.__setattr__(self, "per_purpose", normalized)
        limit = _exact_ratio(self.limit_at, "limit_at")
        reclaim = _exact_ratio(self.reclaim_at, "reclaim_at")
        if not (0 < limit < reclaim <= 1):
            raise InvalidArgument(
                f"水位三区边界须满足 0 < limit_at < reclaim_at <= 1，"
                f"收到 limit_at={self.limit_at!r} / reclaim_at={self.reclaim_at!r}"
            )


class BudgetZone(Enum):
    """预算水位三区：观察 / 限制 / 回收（按占用率与 `limit_at` / `reclaim_at` 判读）。"""

    OBSERVE = "观察"
    LIMIT = "限制"
    RECLAIM = "回收"


@dataclass(frozen=True)
class BudgetReport:
    """预算只读报告（`BudgetArbiter.report()` 的产出）。

    取数链路：`pool.query_budget()` → 按用途的**在用**字节（`allocated_by_purpose`）
    + 双指标水位（`watermark`）+ 负载类型与可压余量判读原文（`I-7`）。

    - `pool_total_bytes`：池持有字节（`watermark.pool_total`）。
    - `effective_held_bytes`：判读采用的口径 = 池持有字节 − 向量化负载下可压的余量
      （负载类型不是「向量化」时不扣，即不压并发容量）。
    - `over_by_purpose`：各封顶标签的在用量超出量（只含设了封顶的标签）。
    - `total_over_bytes`：全局封顶的超支量；`over_bytes`：仲裁目标量
      = max(全局超支, 各标签超封顶合计)。
    - `unaddressable_over_bytes`：不可回收标签（不在 `RECLAIM_ORDER` 的权重 / 通信
      缓冲 / 未声明）自身超封顶的量之和 —— 回收动不了它们。
    - `reusable_by_purpose`：按用途的可复用字节。池对外口只按用途聚合「在用」字节，
      按用途的可复用 / 待回收字节没有对外口 ⇒ 各项为 `None`（不是 0），并进
      `degradations`；本轮给到的按用途可让出量真值在仲裁回报的
      `released_by_purpose`（取自 `ReclaimResult`）。
    - `compressible_bytes` 保留池视图的原文；`compressible_applied_bytes` 是本次
      判读实际扣减的量。
    """

    policy: BudgetPolicy
    zone: BudgetZone
    occupancy: float
    pool_total_bytes: int
    effective_held_bytes: int
    in_use_by_purpose: dict[Purpose, int]
    over_by_purpose: dict[Purpose, int]
    total_over_bytes: int
    over_bytes: int
    unaddressable_over_bytes: int
    workload: WorkloadType
    workload_effective: WorkloadType
    workload_basis: str
    compressible_bytes: int
    compressible_applied_bytes: int
    compressible_reading: str
    source: str
    pool_reusable_bytes: int
    reusable_by_purpose: dict[Purpose, int | None]
    watermark: Watermark
    degradations: tuple[DegradationNotice, ...]


@dataclass(frozen=True)
class AdmissionVerdict:
    """分配准入判定（只判不分配）：允许 / 拒绝 + 建议让位量。

    - `total_headroom_bytes`：全局剩余量（负值 = 已超支）。
    - `purpose_headroom_bytes`：该标签封顶的剩余量；标签未设封顶时为 `None`。
    - `suggested_release_bytes`：被拒时建议先让出的字节数（= 最多还差多少才装得下）。
      拒绝原因是不可回收标签封顶时不给让位数（让位不解决，只能等持有者归还或改封顶）。
    """

    admitted: bool
    nbytes: int
    purpose: Purpose
    zone: BudgetZone
    workload_effective: WorkloadType
    total_headroom_bytes: int
    purpose_headroom_bytes: int | None
    suggested_release_bytes: int
    note: str


@dataclass(frozen=True)
class BudgetArbitrationReport:
    """一次预算仲裁的回报（`BudgetArbiter.arbitrate()` 的产出）。

    - `requested_bytes`：实际交给池的 `target_bytes`（未超支时两者都是 0，池没被调用）。
    - `reclaim`：池返回的 `ReclaimResult` 原文（未调池时为 `None`）。
    - `met_target`：池对本次目标量的判读原文（未调池时为 `None`）。
    - `resolved`：仲裁后超支是否归零（按仲裁后再取一次 `report()` 的实测差判；
      未超支没仲裁时为 `None`，不报成功）。
    - `basis`：让位依据（人话：次序来源 + 目标量怎么算出来的 + 是否允许分层换出）。
    - `accounting_note`：对账提示（池把进程内释放与分层换出分列并按合计判读；
      同一块可能被两处各计一次 —— 本报告不合并这两个数，是否解决以上面的实测差为准）。
    """

    before: BudgetReport
    after: BudgetReport
    requested_bytes: int
    target_bytes: int
    reclaim: ReclaimResult | None
    met_target: bool | None
    resolved: bool | None
    tier_offload: bool
    tier_offload_basis: str
    basis: str
    released_by_purpose: dict[Purpose, int]
    unaddressable_over_bytes: int
    note: str
    degradations: tuple[DegradationNotice, ...]


def _effective_workload(workload: WorkloadType) -> tuple[WorkloadType, str]:
    """判据 3 的负载类型口径：未明确给出（混合）按「生成式」最保守处理。"""
    if workload is WorkloadType.EMBEDDING:
        return (
            WorkloadType.EMBEDDING,
            "池建池入参：向量化（纯余量，可复用量可压，计入可压余量）",
        )
    if workload is WorkloadType.GENERATIVE:
        return (
            WorkloadType.GENERATIVE,
            "池建池入参：生成式（真实并发容量，可复用量不当可压余量）",
        )
    return (
        WorkloadType.GENERATIVE,
        "负载类型未明确给出（池为混合负载）：按「生成式」最保守处理，不压并发容量",
    )


def _zone_of(effective_held: int, total_bytes: int, policy: BudgetPolicy) -> BudgetZone:
    """三位区判读（精确分数比较：刚好压线也不会被浮点误差判错）。"""
    limit = _exact_ratio(policy.limit_at, "limit_at")
    reclaim = _exact_ratio(policy.reclaim_at, "reclaim_at")
    if effective_held * reclaim.denominator >= total_bytes * reclaim.numerator:
        return BudgetZone.RECLAIM
    if effective_held * limit.denominator >= total_bytes * limit.numerator:
        return BudgetZone.LIMIT
    return BudgetZone.OBSERVE


class BudgetArbiter:
    """预算仲裁器：`report()` 只读报告 / `admit()` 分配准入 / `arbitrate()` 超支仲裁。

    不要直接构造：经 `create_tiered_pool(..., budget_policy=...)` 装配（句柄 `.budget`）
    或 `create_budget_arbiter(pool, policy=...)` 独立使用。`bridge` 是装配层内部接线
    （分层换出的让量限幅），独立使用时不给。
    """

    def __init__(
        self,
        pool: BlockPool,
        *,
        policy: BudgetPolicy,
        bridge: Any | None = None,
    ) -> None:
        if not isinstance(pool, BlockPool):
            raise InvalidArgument(
                f"预算仲裁器要一个池实例（create_pool / create_tiered_pool 的产出），收到 {pool!r}"
            )
        if not isinstance(policy, BudgetPolicy):
            raise InvalidArgument(
                f"预算策略必须是 BudgetPolicy，收到 {policy!r}；不给策略就不要装配仲裁器"
                "（装配句柄的 .budget 为 None 即仲裁未启用，如实可查）。"
            )
        self._pool = pool
        self._policy = policy
        self._bridge = bridge

    @property
    def policy(self) -> BudgetPolicy:
        """当前生效的预算策略。"""
        return self._policy

    # ------------------------------------------------------------------
    # 取数（判据 3 的接线口）
    # ------------------------------------------------------------------

    def _read(self) -> BudgetReport:
        """判据 3 取数：`pool.query_budget()`（池自统计；不可用由池原样报错，不吞）。"""
        view = self._pool.query_budget()
        watermark = view.watermark
        effective_workload, workload_basis = _effective_workload(view.workload)
        compressible_applied = (
            view.compressible_bytes if effective_workload is WorkloadType.EMBEDDING else 0
        )
        effective_held = watermark.pool_total - compressible_applied
        in_use = {p: int(view.allocated_by_purpose.get(p, 0)) for p in Purpose}
        caps = self._policy.per_purpose
        over_by_purpose = {p: max(0, in_use[p] - caps[p]) for p in caps}
        total_over = max(0, effective_held - self._policy.total_bytes)
        over_bytes = max(total_over, sum(over_by_purpose.values()))
        unaddressable = sum(
            amount for p, amount in over_by_purpose.items() if p not in _RECLAIMABLE
        )
        degradations: list[DegradationNotice] = [
            DegradationNotice(
                key="per_purpose_reusable_unavailable",
                action=(
                    "按用途的可复用字节取不到：池的对外口只按用途聚合「在用」字节"
                    "（query_budget），按用途的可复用 / 待回收字节没有对外口；"
                    "reusable_by_purpose 各项记 None（不是 0），不猜数"
                ),
                cost=(
                    "按用途「能先让多少」只能以在用量超封顶量与池级可复用量上界给出；"
                    "精确的按用途可复用量要等池接口面解冻（另行排期），对外入口不变"
                ),
            )
        ]
        if (
            view.workload is not WorkloadType.GENERATIVE
            and view.workload is not WorkloadType.EMBEDDING
        ):
            degradations.append(
                DegradationNotice(
                    key="workload_unspecified_conservative",
                    action="负载类型未明确给出（池为混合负载）：按「生成式」最保守处理",
                    cost="不压并发容量：可复用量不当可压余量，准入只看池持有总量",
                )
            )
        return BudgetReport(
            policy=self._policy,
            zone=_zone_of(effective_held, self._policy.total_bytes, self._policy),
            occupancy=effective_held / self._policy.total_bytes,
            pool_total_bytes=watermark.pool_total,
            effective_held_bytes=effective_held,
            in_use_by_purpose=in_use,
            over_by_purpose=over_by_purpose,
            total_over_bytes=total_over,
            over_bytes=over_bytes,
            unaddressable_over_bytes=unaddressable,
            workload=view.workload,
            workload_effective=effective_workload,
            workload_basis=workload_basis,
            compressible_bytes=view.compressible_bytes,
            compressible_applied_bytes=compressible_applied,
            compressible_reading=view.compressible_reading,
            source=view.source,
            pool_reusable_bytes=watermark.pool_reusable,
            reusable_by_purpose={p: None for p in Purpose},
            watermark=watermark,
            degradations=tuple(degradations),
        )

    def report(self) -> BudgetReport:
        """只读预算报告：分区、各标签在用 / 封顶 / 超支、超支量、可压余量判读原文。"""
        return self._read()

    # ------------------------------------------------------------------
    # 分配准入（只判不分配）
    # ------------------------------------------------------------------

    def admit(
        self, nbytes: int, *, purpose: Purpose = Purpose.UNDECLARED
    ) -> AdmissionVerdict:
        """分配准入判定：只判不分配 —— 允许 / 拒绝，被拒时附建议让位量。

        判定严格按判据 3 的负载类型口径：向量化负载把可复用量（可压余量）计入剩余量；
        生成式 / 未明确给出时不压并发容量，剩余量只看池持有总量。本方法不调用任何分配
        操作，也不改池的状态。
        """
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes <= 0:
            raise InvalidArgument(f"nbytes 必须是正 int，收到 {nbytes!r}")
        if not isinstance(purpose, Purpose):
            raise InvalidArgument(
                f"用途标签必须取自 Purpose 枚举（六类），收到 {purpose!r}"
            )
        rep = self._read()
        caps = self._policy.per_purpose
        total_headroom = self._policy.total_bytes - rep.effective_held_bytes
        purpose_headroom: int | None = (
            caps[purpose] - rep.in_use_by_purpose[purpose] if purpose in caps else None
        )
        admitted = nbytes <= total_headroom and (
            purpose_headroom is None or nbytes <= purpose_headroom
        )
        need_total = max(0, nbytes - total_headroom)
        need_purpose = 0 if purpose_headroom is None else max(0, nbytes - purpose_headroom)
        if admitted:
            suggested = 0
            note = (
                f"允许：{nbytes} 字节未超封顶（全局剩余 {total_headroom} 字节"
                + (
                    f"，{purpose.value} 标签剩余 {purpose_headroom} 字节"
                    if purpose_headroom is not None
                    else "，该标签未设封顶"
                )
                + "）。本判定只判不分配，分配仍走池自己的分配口。"
            )
        elif purpose not in _RECLAIMABLE and need_purpose > 0 and need_purpose >= need_total:
            suggested = 0
            note = (
                f"拒绝：{purpose.value} 标签超封顶（还差 {need_purpose} 字节）。该标签"
                "按 I-12 永不被回收，让位不解决 —— 只能等持有者归还或改封顶。"
            )
        else:
            suggested = max(need_total, need_purpose)
            note = (
                f"拒绝：放不下 {nbytes} 字节（全局还差 {need_total} 字节、标签还差 "
                f"{need_purpose} 字节）。建议先让出 {suggested} 字节"
                "（arbitrate() 会按 RECLAIM_ORDER 让位并如实回报是否解决）。"
            )
        return AdmissionVerdict(
            admitted=admitted,
            nbytes=nbytes,
            purpose=purpose,
            zone=rep.zone,
            workload_effective=rep.workload_effective,
            total_headroom_bytes=total_headroom,
            purpose_headroom_bytes=purpose_headroom,
            suggested_release_bytes=suggested,
            note=note,
        )

    # ------------------------------------------------------------------
    # 超支仲裁（触发让位）
    # ------------------------------------------------------------------

    def _resolve_tier_offload(
        self, allow: bool | None
    ) -> tuple[bool, str, tuple[DegradationNotice, ...]]:
        """分层换出开关：`None` = 池接线了就许、没接线就不许（口径写进 basis）。"""
        wired = bool(self._pool.query_capability().tier_offload_wired)
        if allow is True:
            return (
                True,
                "调用方显式允许分层换出（未接线时由池原样报 NotWired，不吞）",
                (),
            )
        if allow is False:
            return False, "调用方显式不许分层换出：只做池内可复用块的进程内回收", ()
        if self._bridge is not None:
            if self._bridge.attached:
                return (
                    True,
                    "默认口径：换出回调已登记且分层管理器已挂接 ⇒ 允许分层换出",
                    (),
                )
            return (
                False,
                "默认口径：换出回调已登记但分层管理器未挂接（建管理器失败退一级）⇒ "
                "不许分层换出；显式 allow_tier_offload=True 时照池口径报 NotWired",
                (
                    DegradationNotice(
                        key="tier_offload_unavailable",
                        action="分层换出未接线：管理器未挂接（退一级），本轮按不许分层换出处理",
                        cost="只能做池内可复用块的进程内回收，级二扩容收益用不上",
                    ),
                ),
            )
        if wired:
            return (
                True,
                "默认口径：池已登记换出回调 ⇒ 允许分层换出（独立裁决器没有管理器句柄，"
                "分层侧让量沿用池既有压力口径）",
                (),
            )
        return (
            False,
            "默认口径：建池时未登记换出回调 ⇒ 不许分层换出（显式 True 照池口径报 NotWired）",
            (
                DegradationNotice(
                    key="tier_offload_unwired",
                    action="建池时未登记换出回调：分层换出不可用",
                    cost="只能做池内可复用块的进程内回收",
                ),
            ),
        )

    def arbitrate(self, *, allow_tier_offload: bool | None = None) -> BudgetArbitrationReport:
        """超支仲裁：算让位量 → 调池回收一次 → 再取数对账。

        - 未超支：不调池、`reclaim is None`、`met_target is None`，不报成功（`I-10`）。
        - 超支：`target_bytes` = max(全局超支, 各标签超封顶合计)，按 `RECLAIM_ORDER`
          让位；只动 `可复用` 块与（允许时）分层换出，`在用` 块等持有者归还。
        - 允许分层换出且换出桥在位时，把本次目标量绑定到换出桥：管理器按
          `target_bytes` 限住换出量（同时保留强制压力口径以越过水位门限），让多少可控。
        - `resolved` 按仲裁后再取一次 `report()` 的实测差判，不拿池的 `met_target` 冒充
          （不可回收标签超封顶时池的目标量达成也不等于超支已解决）。
        """
        if allow_tier_offload is not None and not isinstance(allow_tier_offload, bool):
            raise InvalidArgument(
                f"allow_tier_offload 只能是 True / False / None（None = 池接线了就许），"
                f"收到 {allow_tier_offload!r}"
            )
        before = self._read()
        use_tier, tier_basis, tier_degs = self._resolve_tier_offload(allow_tier_offload)
        accounting_note = (
            "对账提示：池的 ReclaimResult 把进程内释放（released_bytes）与分层换出"
            "（tier_offloaded_bytes）分列并按合计判读 met_target；同一块可能先被分层换出、"
            "随后被进程内交回底座而两处各计一次（既有对账瑕疵）。本报告不合并这两个数，"
            "超支是否解决以仲裁前后 report() 的实测差为准。"
        )
        if before.over_bytes <= 0:
            return BudgetArbitrationReport(
                before=before,
                after=before,
                requested_bytes=0,
                target_bytes=0,
                reclaim=None,
                met_target=None,
                resolved=None,
                tier_offload=use_tier,
                tier_offload_basis=tier_basis,
                basis="未超预算：未计算让位量、未调池回收。",
                released_by_purpose={},
                unaddressable_over_bytes=before.unaddressable_over_bytes,
                note="未超预算，无需仲裁（不调池、不报成功：I-10 空操作不报成功）。",
                degradations=before.degradations + tier_degs,
            )
        target = before.over_bytes
        order = " → ".join(p.value for p in RECLAIM_ORDER)
        basis = (
            f"让位次序复用池的 RECLAIM_ORDER（{order}）；权重 / 通信缓冲 / 未声明按 I-12 "
            f"永不让。让位量按 target_bytes={target} 精确给定"
            f"（= max(全局超支 {before.total_over_bytes} 字节, 各标签超封顶合计 "
            f"{sum(before.over_by_purpose.values())} 字节)）；不用压力等级口径。"
            f"本轮分层换出={use_tier}：{tier_basis}。"
        )
        bound = bool(use_tier and self._bridge is not None)
        if bound:
            self._bridge.bind_evict_target(target)
        try:
            reclaim = self._pool.reclaim(
                target_bytes=target, allow_tier_offload=use_tier
            )
        finally:
            if bound:
                self._bridge.bind_evict_target(None)
        after = self._read()
        resolved = after.over_bytes == 0
        released_by_purpose = dict(reclaim.released_by_purpose)
        if resolved:
            note = (
                f"仲裁后已回到封顶内（超封顶量 {before.over_bytes} → 0 字节）；"
                f"池判读 met_target={reclaim.met_target}。"
            )
        else:
            note = (
                f"超支未完全解决：仲裁后仍有 {after.over_bytes} 字节超封顶"
                f"（其中不可回收标签 {after.unaddressable_over_bytes} 字节，"
                "回收动不了，不用回收冒充解决）；"
                f"池判读 met_target={reclaim.met_target}（池的目标量口径）。"
            )
        return BudgetArbitrationReport(
            before=before,
            after=after,
            requested_bytes=target,
            target_bytes=target,
            reclaim=reclaim,
            met_target=reclaim.met_target,
            resolved=resolved,
            tier_offload=use_tier,
            tier_offload_basis=tier_basis,
            basis=basis,
            released_by_purpose=released_by_purpose,
            unaddressable_over_bytes=after.unaddressable_over_bytes,
            note=note,
            degradations=before.degradations + after.degradations + tier_degs,
        )


def create_budget_arbiter(pool: BlockPool, *, policy: BudgetPolicy) -> BudgetArbiter:
    """建一个独立的预算仲裁器（不依赖分层存储）：`report` / `admit` / `arbitrate`。

    独立使用时没有分层换出接线（`allow_tier_offload=None` 按池自己的「换出回调是否已
    登记」判）；超支仲裁走池的 `reclaim(target_bytes=...)`。未声明策略就不建 —— 不给
    空壳：`policy` 必须是 `BudgetPolicy`。
    """
    return BudgetArbiter(pool, policy=policy)
