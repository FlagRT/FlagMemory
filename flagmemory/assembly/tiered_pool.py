"""显存三段接通的装配层：池的压力回收 → 分层存储管理器决策 → 搬运后端。

**三段怎么接**（单向；装配层是全仓唯一同时知道池实例与管理器实例的地方）::

    pool.reclaim(pressure=..., allow_tier_offload=True)
      └─ 建池时登记的换出回调（= _OffloadBridge）
           └─ manager.evict(候选块号, pressure=reclaim_pressure)
                └─ TierBackend.copy_out / confirm / …
      ◄─ EvictResult.evicted_bytes 记为 ReclaimResult.tier_offloaded_bytes

**为什么需要一层壳**（先有鸡先有蛋）：池的换出回调只能在建池时登记，而管理器必须在池
之后才能建（`create_tier_manager(pool, ...)` 要池已存在）。所以建池时先塞一个延迟绑定
的可调用壳 `_OffloadBridge`，管理器建好后再 attach 到壳上 —— 池侧看到的始终是同一个可
调用对象，池与管理器的既有代码一行不改（池侧不变量 `T-5` 照旧：池不 import 分层存储）。

**不给空壳**：管理器未挂接（还没建好、或建失败退一级）时，壳仍抛池的 `NotWired`，不静默
返回 0。管理器建失败（级二容量不够 `T-8`、无搬运后端 `T-11`、水位不可用 `T-1`、后端标识
与池不一致……）时**池照常可用**（退一级），失败原因留在 `TieredPool.manager_error`。

**两件权宜（登记在 ADR-0054 §6.2）**：

1. 压力口径由装配入口的 `reclaim_pressure` 显式给定（默认 `HIGH`），装配层不猜 —— 换出
   回调的签名只收池实例，池不传压力等级，所以由装配入口定这一次的口径；
2. KV 候选块号由 `KvCandidateLedger` 台账自备 —— 池没有「枚举在用块号」的对外口。

**芯片差异**：本模块不出现任何芯片名；后端分派只在 `assembly/registry.py` 那一张表
里。**显式传 `tier_backend` 为主**，不传时才按 `pool.query_capability().backend_name`
查表（可选便捷口；表里四个键是未核实取值，见 `registry.py` 模块头）。

**级三**：维持留位（`tier3_backend_registered` 恒假），本层不实现第三级。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..pool import (
    BlockPool,
    InvalidArgument,
    NotWired,
    PoolForm,
    PressureLevel,
    TierSpec,
    WorkloadType,
    create_pool,
)
from ..pool.base import BaseAllocator
from ..pool.types import DestroyReport
from ..tiering.manager import (
    TierBackend,
    TierDestroyReport,
    TierError,
    TierManager,
    TierPolicy,
    TierRegistration,
    create_tier_manager,
    destroy_tier_manager,
)
from .candidates import KvCandidateLedger
from .registry import resolve_tier_backend

__all__ = ["TieredPool", "TieredCloseReport", "create_tiered_pool", "_OffloadBridge"]


class _OffloadBridge:
    """建池时登记的空壳换出回调；管理器建好后 `attach`。池侧始终看到同一个可调用对象。

    `__call__` 是池的换出回调契约（`Callable[[BlockPool], int]` 形状）：收池实例、返回
    换出字节数。池只在 `reclaim(..., allow_tier_offload=True)` 时调它一次。
    """

    def __init__(self, candidates: KvCandidateLedger, pressure: PressureLevel) -> None:
        self._manager: TierManager | None = None
        self._candidates = candidates
        self._pressure = pressure

    @property
    def attached(self) -> bool:
        """管理器是否已挂接（未挂接时 `__call__` 报 `NotWired`）。"""
        return self._manager is not None

    def attach(self, manager: TierManager) -> None:
        self._manager = manager

    def __call__(self, pool: BlockPool) -> int:
        if self._manager is None:
            raise NotWired(
                "分层换出回调已登记但装配未完成：管理器尚未挂接（或建失败退一级）。"
                "按「不给空壳」的纪律这里报 NotWired，不返回假成功；池本体照常可用。"
            )
        result = self._manager.evict(
            self._candidates.kv_block_ids(pool), pressure=self._pressure
        )
        return result.evicted_bytes


@dataclass(frozen=True)
class TieredCloseReport:
    """`TieredPool.close()` 的产出：先销毁管理器的报告 + 后销毁池的报告。"""

    #: 管理器销毁报告；没建成管理器（退一级）时为 None
    tier: TierDestroyReport | None
    #: 池的销毁报告（`DestroyReport.completed` 为真 = 安全资源已全部交回）
    pool: DestroyReport


class TieredPool:
    """装配句柄：池 / 管理器 / 注册结论 三个句柄拿在一起（`create_tiered_pool` 的返回值）。

    不要直接构造：走 `create_tiered_pool`，它负责建池、登记换出回调、建管理器并按
    需要把管理器挂接到回调上。返回句柄而不是元组，是为了将来加第四段（例如级三后端）
    时只加属性、不破坏既有调用。
    """

    def __init__(
        self,
        *,
        pool: BlockPool,
        manager: TierManager | None,
        registration: TierRegistration | None,
        manager_error: TierError | None,
        bridge: _OffloadBridge,
        candidates: KvCandidateLedger,
    ) -> None:
        self._pool = pool
        self._manager = manager
        self._registration = registration
        self._manager_error = manager_error
        self._bridge = bridge
        self._candidates = candidates
        self._close_report: TieredCloseReport | None = None

    # —— 只读属性 ——

    @property
    def pool(self) -> BlockPool:
        """池本体（`create_pool` 的产出）：压力回收、分配、查询都走它。"""
        return self._pool

    @property
    def manager(self) -> TierManager | None:
        """分层存储管理器；管理器报错不启（退一级）时为 None，原因见 `manager_error`。"""
        return self._manager

    @property
    def registration(self) -> TierRegistration | None:
        """搬运后端的注册结论（声明 / 实测能力与降级项）；退一级时为 None。"""
        return self._registration

    @property
    def manager_error(self) -> TierError | None:
        """管理器没建成的**原因**（`TierError` 家族：`TierConfigError` / `TierUnavailable` / …）。

        `None` = 管理器建成了。不静默：退一级这件事必须可查（I-10 口径）。
        """
        return self._manager_error

    @property
    def candidates(self) -> KvCandidateLedger:
        """KV 候选块号台账：业务侧把可换出的 KV 块号 `track` 进来（见 candidates.py）。"""
        return self._candidates

    # —— 收尾 ——

    def close(
        self, *, wait_for_drain: bool = True, timeout_s: float | None = None
    ) -> TieredCloseReport:
        """按「先销毁管理器、后销毁池」的顺序收尾（两级各自排空）。

        **在途搬运不静默丢弃**：管理器还有在途搬运且排不空（`wait_for_drain=False` 时
        直接报，或 `wait_for_drain=True` 但 `timeout_s` 内没排完）⇒ 抛 `TierError` 并把
        在途清单写在报文里，**两级都不标销毁**，池照旧可用 —— 先用
        `manager.poll_transfers()` 排空再重试。
        重复调用返回第一次的报告（幂等）。
        """
        if self._close_report is not None:
            return self._close_report
        tier_report: TierDestroyReport | None = None
        if self._manager is not None:
            tier_report = destroy_tier_manager(
                self._manager, wait_for_drain=wait_for_drain, timeout_s=timeout_s
            )
            if tier_report.timed_out:
                raise TierError(
                    f"管理器仍有在途搬运 {tier_report.in_flight}，不静默丢弃："
                    "先 manager.poll_transfers() 排空，或以足够的 timeout_s 重试；"
                    "两级均未标销毁，池照旧可用。"
                )
        pool_report = self._pool.destroy_pool(
            wait_for_drain=wait_for_drain, timeout_s=timeout_s
        )
        self._close_report = TieredCloseReport(tier=tier_report, pool=pool_report)
        return self._close_report


def create_tiered_pool(
    backend: Any,
    *,
    level2_capacity_bytes: int,
    device_index: int = 0,
    form: PoolForm = PoolForm.AUTO,
    workload: WorkloadType = WorkloadType.MIXED,
    base_allocator: BaseAllocator | None = None,
    tier_spec: TierSpec | None = None,
    policy: TierPolicy | None = None,
    transfer_stream: Any | None = None,
    tier_backend: TierBackend | None = None,
    reclaim_pressure: PressureLevel = PressureLevel.HIGH,
    **pool_kwargs: Any,
) -> TieredPool:
    """把「池 + 分层存储管理器 + 搬运后端」一次装起来，返回 `TieredPool` 句柄。

    装配顺序固定：建空壳回调 → `create_pool(..., offload_callback=壳)` → 定搬运后端 →
    `create_tier_manager(pool, 后端, ...)` → 壳挂接管理器。装配完成后一次压力回收就真的
    走完整条路::

        tiered = create_tiered_pool(backend, level2_capacity_bytes=16 << 30, base_allocator=alloc)
        tiered.candidates.track(kv_block_id)                       # 记下可换出的 KV 块
        tiered.pool.reclaim(pressure=PressureLevel.HIGH, allow_tier_offload=True)

    参数：

    - `backend` / `device_index` / `form` / `workload` / `base_allocator` / `tier_spec`：
      池要的那一套，原样交给 `create_pool`（缺省值与 `create_pool` 现行口径一致）；
      池其余建池参数（`tier_count` / `reuse` / `barrier_timeout_s` …）经 `**pool_kwargs`
      原样透传，装配层不复述池的参数表。**不要传 `offload_callback`** —— 换出回调由
      装配层登记的空壳占位。
    - `level2_capacity_bytes` / `policy` / `transfer_stream`：管理器要的那一套，原样交给
      `create_tier_manager`（级二容量不给缺省：`T-8` 要按池容量算，装配层不替调用方定）。
    - `tier_backend`：搬运后端接线层实例。**显式给为主**；不给时才按
      `pool.query_capability().backend_name` 查 `assembly/registry.py` 的表（可选便捷口，
      表里的键是未核实取值）。
    - `reclaim_pressure`：压力回收触发换出时的压力口径（默认 `HIGH`）。换出回调只收池
      实例、拿不到 `reclaim` 的压力等级，所以由装配入口显式给定这一次的口径（权宜，
      ADR-0054 §6.2）。

    失败口径：

    - 建池本身失败（L0 核心能力不齐、形态定不下来……）原样上抛，与 `create_pool` 一致；
    - **管理器报错不启**（`TierError` 家族：级二容量不大于级一 `T-8`、无搬运后端 `T-11`、
      设备侧水位不可用 `T-1`、搬运后端标识与池不一致…）⇒ 不抛，返回退一级的句柄：
      `manager` / `registration` 为 None、`manager_error` 给出原因，池照常可用，
      `reclaim(allow_tier_offload=True)` 仍报 `NotWired`（不给空壳）；
    - 非 `TierError` 的异常（搬运后端不是协议实现、方法缺一半…）属接线写法错误，
      原样上抛，不吞。
    """
    if not isinstance(reclaim_pressure, PressureLevel):
        raise InvalidArgument(
            f"reclaim_pressure 必须取自 PressureLevel，收到 {reclaim_pressure!r}；"
            "装配层不猜压力口径（ADR-0054 §6.2）。"
        )

    candidates = KvCandidateLedger()
    bridge = _OffloadBridge(candidates, reclaim_pressure)
    pool = create_pool(
        backend,
        device_index=device_index,
        form=form,
        workload=workload,
        base_allocator=base_allocator,
        tier_spec=tier_spec,
        offload_callback=bridge,
        **pool_kwargs,
    )

    adapter = tier_backend
    try:
        if adapter is None:
            adapter = resolve_tier_backend(pool.query_capability().backend_name)
        manager = create_tier_manager(
            pool,
            adapter,
            level2_capacity_bytes=level2_capacity_bytes,
            policy=policy,
            transfer_stream=transfer_stream,
        )
    except TierError as exc:
        # 管理器报错不启：池照常可用（退一级），壳保持未挂接 ⇒ 换出仍报 NotWired。
        return TieredPool(
            pool=pool,
            manager=None,
            registration=None,
            manager_error=exc,
            bridge=bridge,
            candidates=candidates,
        )

    bridge.attach(manager)
    # 注册结论从管理器的能力视图取（与 create_tier_manager 内部 _register 的产出同源）：
    # 管理器的对外查询口把 backend_id / declared / probed / degradations 原样摊开了。
    capability = manager.query_tier_capability()
    assert capability.declared is not None and capability.probed is not None
    registration = TierRegistration(
        backend_id=capability.backend_id,
        declared=capability.declared,
        probed=capability.probed,
        degradations=capability.degradations,
    )
    return TieredPool(
        pool=pool,
        manager=manager,
        registration=registration,
        manager_error=None,
        bridge=bridge,
        candidates=candidates,
    )
