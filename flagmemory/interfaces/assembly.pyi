# 装配层 · 对外接口的类型存根
#
# 这是什么：`flagmemory/assembly/` 的**机器可读接口声明** —— 一个装配入口
# `create_tiered_pool`、一个装配句柄 `TieredPool`、一本 KV 候选块号台账
# `KvCandidateLedger`、一张芯片分派表（`registry.py`）、以及按用途标签的预算
# 仲裁面（`budget.py`：`BudgetPolicy` / `BudgetArbiter` / `create_budget_arbiter`）。
# 接口语言面沿用《显存池概念与设计基础》第五节的现行口径（类型存根 + 接口文档，
# ADR-0015，登记处 = 指挥台仓 decisions/；本层的决策依据是 ADR-0054 与 §6 追加修订节）。
#
# 这不是什么：不是实现，也不是另一套签名。存根与实现**同一套形参**，由
# `tests/interfaces/test_assembly_stub_matches_impl.py` 逐个核对（形参名、形参种类、
# 有无缺省值、有无返回标注），不一致就红 —— 这条进 CI。
#
# 碎片整理（独立入口）：`FragmentationPolicy` / `FragmentationController` /
# `CompactionReport` 与 `create_fragmentation_controller`；不给 `compact_policy` 时句柄
# `.compactor is None`（整理未启用，如实可查）。触发以独立入口为主，不写死进预算仲裁。
#
# 池的 15 条对外接口不在这里（见 pool.pyi）；分层存储管理器的 10 条不在这里
# （见 tier.pyi）。装配层只经它们的对外口驱动两者，不改它们。
#
# 两件权宜（ADR-0054 §6.2）：压力口径由入口的 reclaim_pressure 显式给定；
# KV 候选块号由 KvCandidateLedger 台账自备。级三维持留位，本层不实现第三级。
#
# 预算仲裁（按用途标签）：不给 budget_policy 时句柄 `.budget is None`（仲裁未启用，
# 如实可查）。长期归属：池的对外接口面解冻时整块下沉 `flagmemory/pool/budget.py`，
# 对外入口（`BudgetPolicy` / `BudgetArbiter` / `create_budget_arbiter` 与
# `report` / `admit` / `arbitrate`）与返回结构不变。

from enum import Enum
from typing import Any, Mapping

from flagmemory.pool import (
    BlockPool,
    PressureLevel,
    PoolForm,
    TierSpec,
    WorkloadType,
)
from flagmemory.pool.base import BaseAllocator
from flagmemory.pool.types import (
    AuditView,
    DegradationNotice,
    DestroyReport,
    FragmentationView,
    ReclaimResult,
    Watermark,
)
from flagmemory.pool import Purpose
from flagmemory.tiering.manager import (
    TierBackend,
    TierDestroyReport,
    TierError,
    TierManager,
    TierPolicy,
    TierRegistration,
)

class KvCandidateLedger:
    """KV 候选块号台账（显式权宜：池没有枚举在用块号的对外口）。"""

    def __init__(self) -> None: ...
    def __len__(self) -> int: ...
    def track(self, block_id: int) -> None:
        """记一个可能换出的 KV 块号（幂等）。"""
        ...
    def forget(self, block_id: int) -> None:
        """销掉一个块号（幂等）。"""
        ...
    def tracked(self) -> tuple[int, ...]:
        """台账里记着的块号（按记账先后），不查池。"""
        ...
    def kv_block_ids(self, pool: BlockPool) -> tuple[int, ...]:
        """给出仍可作候选的块号，顺手剔除已失效的块号。"""
        ...

class BudgetPolicy:
    """预算声明与配置面：全局封顶 + 按用途封顶 + 水位三区边界（观察 / 限制 / 回收）。"""

    total_bytes: int
    per_purpose: Mapping[Purpose, int]
    limit_at: float
    reclaim_at: float
    def __init__(
        self,
        total_bytes: int,
        per_purpose: Mapping[Purpose, int] = ...,
        limit_at: float = ...,
        reclaim_at: float = ...,
    ) -> None: ...

class BudgetZone(Enum):
    """预算水位三区：观察 / 限制 / 回收。"""

    OBSERVE: Any
    LIMIT: Any
    RECLAIM: Any

class BudgetReport:
    """预算只读报告：分区、按用途在用 / 封顶 / 超支、超支量、可压余量判读原文。"""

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

class AdmissionVerdict:
    """分配准入判定（只判不分配）：允许 / 拒绝 + 建议让位量。"""

    admitted: bool
    nbytes: int
    purpose: Purpose
    zone: BudgetZone
    workload_effective: WorkloadType
    total_headroom_bytes: int
    purpose_headroom_bytes: int | None
    suggested_release_bytes: int
    note: str

class BudgetArbitrationReport:
    """一次预算仲裁的回报：请求量、ReclaimResult 原文、让位依据、超支是否解决。"""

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

class BudgetArbiter:
    """预算仲裁器：report() 只读报告 / admit() 分配准入 / arbitrate() 超支仲裁。"""

    def __init__(
        self,
        pool: BlockPool,
        *,
        policy: BudgetPolicy,
        bridge: Any | None = ...,
    ) -> None: ...
    @property
    def policy(self) -> BudgetPolicy: ...
    def report(self) -> BudgetReport:
        """只读预算报告；取数走池的 query_budget（判据 3）。"""
        ...
    def admit(self, nbytes: int, *, purpose: Purpose = ...) -> AdmissionVerdict:
        """分配准入判定：只判不分配，被拒时附建议让位量。"""
        ...
    def arbitrate(
        self, *, allow_tier_offload: bool | None = ...
    ) -> BudgetArbitrationReport:
        """超支仲裁：算让位量 → 调池回收一次 → 再取数对账；未超支不调池、不报成功。"""
        ...

class FragmentationPolicy:
    """整理策略与配置面：目标档 / 是否允许交回底座 / 保留水线 / 池门槛 / 水位参考。"""

    target_tiers: tuple[int, ...] | None
    allow_return_to_base: bool
    keep_reusable_bytes: int
    min_pool_bytes: int
    trigger_min_engine_ratio: float | None
    def __init__(
        self,
        target_tiers: tuple[int, ...] | None = ...,
        allow_return_to_base: bool = ...,
        keep_reusable_bytes: int = ...,
        min_pool_bytes: int = ...,
        trigger_min_engine_ratio: float | None = ...,
    ) -> None: ...

class FragmentationReport:
    """碎片视图的只读报告：池碎片视图原文 + 目标档可复用分布 + 会被整档交回的档位。"""

    policy: FragmentationPolicy
    view: FragmentationView
    target_tiers: tuple[int, ...]
    reusable_by_tier: dict[int, tuple[int, int]]
    eligible_tiers: tuple[int, ...]
    skipped_tiers: tuple[int, ...]
    eligible_blocks: int
    eligible_bytes: int
    keep_reusable_bytes: int
    limits: str

class CompactionReport:
    """一次碎片整理的回报：动作、逐档交回、前后碎片与审计视图、判据说明与限制。"""

    policy: FragmentationPolicy
    action: str
    target_tiers: tuple[int, ...]
    acted_tiers: tuple[int, ...]
    skipped_tiers: tuple[int, ...]
    before: FragmentationView
    after: FragmentationView
    audit_before: AuditView
    audit_after: AuditView
    per_tier: dict[int, tuple[int, int]]
    returned_blocks: int
    returned_bytes: int
    kept_reusable_bytes: int
    improved: bool
    note: str
    basis: str
    limits: str
    degradations: tuple[DegradationNotice, ...]

class FragmentationController:
    """碎片整理控制器：report() 只读 / should_compact() 只判不做 / compact() 执行。"""

    def __init__(self, pool: BlockPool, *, policy: FragmentationPolicy) -> None: ...
    @property
    def policy(self) -> FragmentationPolicy: ...
    def report(self) -> FragmentationReport:
        """只读碎片报告：池 query_fragmentation 原文 + 目标档可复用分布（只算不做）。"""
        ...
    def should_compact(self) -> tuple[bool, str]:
        """只判不做：是否值得整理 + 人话原因；未命中明说，不报成功。"""
        ...
    def compact(
        self,
        *,
        tier_bytes: int | None = ...,
        allow_return_to_base: bool | None = ...,
    ) -> CompactionReport:
        """按档调池 compact（交回可复用块）并汇总如实回报；无改善不报成功。"""
        ...

class TieredCloseReport:
    """close() 的产出：管理器的销毁报告（退一级时为 None）+ 池的销毁报告。"""

    tier: TierDestroyReport | None
    pool: DestroyReport

class TieredPool:
    """装配句柄：池 / 管理器 / 注册结论 三个句柄拿在一起。不要直接构造，走 create_tiered_pool。"""

    @property
    def pool(self) -> BlockPool: ...
    @property
    def manager(self) -> TierManager | None: ...
    @property
    def registration(self) -> TierRegistration | None: ...
    @property
    def manager_error(self) -> TierError | None: ...
    @property
    def candidates(self) -> KvCandidateLedger: ...
    @property
    def budget(self) -> BudgetArbiter | None: ...
    @property
    def compactor(self) -> FragmentationController | None: ...
    def close(
        self, *, wait_for_drain: bool = ..., timeout_s: float | None = ...
    ) -> TieredCloseReport:
        """先销毁管理器、后销毁池；在途搬运不静默丢弃（抛 TierError 且两级都不标销毁）。"""
        ...

def create_tiered_pool(
    backend: Any,
    *,
    level2_capacity_bytes: int,
    device_index: int | None = ...,
    form: PoolForm | None = ...,
    workload: WorkloadType | None = ...,
    base_allocator: BaseAllocator | None = ...,
    tier_spec: TierSpec | None = ...,
    policy: TierPolicy | None = ...,
    transfer_stream: Any | None = ...,
    tier_backend: TierBackend | None = ...,
    budget_policy: BudgetPolicy | None = ...,
    compact_policy: FragmentationPolicy | None = ...,
    reclaim_pressure: PressureLevel = ...,
    **pool_kwargs: Any,
) -> TieredPool:
    """一次装起池 + 分层管理器 + 搬运后端。管理器报错不启 ⇒ 退一级（manager 为 None），池照常可用。"""
    ...
    # 池侧透传参数（device_index / form / workload / base_allocator / tier_spec）缺省 None
    # 表示「用池自己的默认值」，装配层不复述池的默认值、只把调用方给了的参数传下去。
    # tier_backend 不传且按 backend_name 查表失败（未登记 / 表项坏掉）⇒ 装配期直接抛
    # TierUnavailable，不退一级（调用方写错，属编程错误）。
    # budget_policy 不给 ⇒ 句柄 .budget 为 None（预算仲裁未启用，如实可查）。
    # compact_policy 不给 ⇒ 句柄 .compactor 为 None（碎片整理未启用，如实可查）。

def create_budget_arbiter(pool: BlockPool, *, policy: BudgetPolicy) -> BudgetArbiter:
    """建独立预算仲裁器（不依赖分层存储）；policy 必须是 BudgetPolicy（不给空壳）。"""
    ...

def create_fragmentation_controller(
    pool: BlockPool, *, policy: FragmentationPolicy
) -> FragmentationController:
    """建独立碎片整理控制器（只建池也行）；policy 必须是 FragmentationPolicy（不给空壳）。"""
    ...

def resolve_tier_backend(backend_id: str) -> TierBackend:
    """按后端标识查芯片分派表（可选便捷口；未登记 ⇒ TierUnavailable）。"""
    ...

#: 每个键各自的核实状态（逐键登记、互不牵连；当前仅 `ascend` 为 True，逐键依据与日期见
#: registry.py 的注释）。
REGISTRY_KEY_VERIFICATION: Mapping[str, bool]
#: 后端标识 → 「接线层模块:类名」的只读映射（字符串路径，不在模块顶层 import 接线层）。
TIER_BACKEND_REGISTRY: Mapping[str, str]
