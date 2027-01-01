# 装配层 · 对外接口的类型存根
#
# 这是什么：`flagmemory/assembly/` 的**机器可读接口声明** —— 一个装配入口
# `create_tiered_pool`、一个装配句柄 `TieredPool`、一本 KV 候选块号台账
# `KvCandidateLedger`、一张芯片分派表（`registry.py`）。接口语言面沿用
# 《显存池概念与设计基础》第五节的现行口径（类型存根 + 接口文档，ADR-0015，
# 登记处 = 指挥台仓 decisions/；本层的决策依据是 ADR-0054 与 §6 追加修订节）。
#
# 这不是什么：不是实现，也不是另一套签名。存根与实现**同一套形参**，由
# `tests/interfaces/test_assembly_stub_matches_impl.py` 逐个核对（形参名、形参种类、
# 有无缺省值、有无返回标注），不一致就红 —— 这条进 CI。
#
# 池的 15 条对外接口不在这里（见 pool.pyi）；分层存储管理器的 10 条不在这里
# （见 tier.pyi）。装配层只经它们的对外口驱动两者，不改它们。
#
# 两件权宜（ADR-0054 §6.2）：压力口径由入口的 reclaim_pressure 显式给定；
# KV 候选块号由 KvCandidateLedger 台账自备。级三维持留位，本层不实现第三级。

from typing import Any, Mapping

from flagmemory.pool import BlockPool, PressureLevel, PoolForm, TierSpec, WorkloadType
from flagmemory.pool.base import BaseAllocator
from flagmemory.pool.types import DestroyReport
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
    reclaim_pressure: PressureLevel = ...,
    **pool_kwargs: Any,
) -> TieredPool:
    """一次装起池 + 分层管理器 + 搬运后端。管理器报错不启 ⇒ 退一级（manager 为 None），池照常可用。"""
    ...
    # 池侧透传参数（device_index / form / workload / base_allocator / tier_spec）缺省 None
    # 表示「用池自己的默认值」，装配层不复述池的默认值、只把调用方给了的参数传下去。
    # tier_backend 不传且按 backend_name 查表失败（未登记 / 表项坏掉）⇒ 装配期直接抛
    # TierUnavailable，不退一级（调用方写错，属编程错误）。

def resolve_tier_backend(backend_id: str) -> TierBackend:
    """按后端标识查芯片分派表（可选便捷口；未登记 ⇒ TierUnavailable）。"""
    ...

#: 每个键各自的核实状态（逐键登记、互不牵连；当前仅 `ascend` 为 True，逐键依据与日期见
#: registry.py 的注释）。
REGISTRY_KEY_VERIFICATION: Mapping[str, bool]
#: 后端标识 → 「接线层模块:类名」的只读映射（字符串路径，不在模块顶层 import 接线层）。
TIER_BACKEND_REGISTRY: Mapping[str, str]
