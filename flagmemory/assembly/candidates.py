"""KV 候选块号台账：装配层自备的一本账（显式权宜，ADR-0054 §6.2）。

**它补的是哪一处缺口**：池的换出回调只收一个入参（池实例）—— 既不传目标量也不传
压力等级，更不给一串可换出的候选块号；而管理器 `evict` 要的正是一串候选块号。
池的块账本是私有的，15 条对外接口里没有「枚举在用块号」这一口（`query_audit`
只给计数）。所以由装配层自己记：调用方把「这块装着 KV、可以换出」的块号记在台账里，
池压力回收触发时装配层按台账给出候选。

**为什么写明这是权宜、长期往哪收**：长久做法是**池侧补一个只读的在用块枚举口**
（只给块号，不交出账本，不改池的既有语义）—— 到了那一天这本台账就没有存在必要，
装配层改成直接向池要候选。补这个口要动池的 15 条对外接口面，属「接口语言面正式
冻结」那条主线，另行排期；本轮不动池，故先由装配层记账，并在此登记为已知权宜。

**这本账只管两件事**：记账；读时过滤活性。用途标签（KV / 权重 / 通信缓冲 / 未声明 /
临时工作区 / 激活）的过滤**不在这里**做 —— 那是管理器的 T-3 职责（`evict` 的候选
收集按 `pool.block_view(...).purpose` 判，永不下放的五类由管理器拒绝并计审计），
这里不重复第二套判据，免得两处口径各说各话。

**失效块号怎么处理**：池的块号每次租用都更新、旧号不再复用（凭据规则），所以读时
发现「已不是本池当前活租约」的块号可以直接从台账剔除，不会误伤后来的新块，也不会
让台账随换出次数无限长。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..pool import InvalidArgument, PoolError

if TYPE_CHECKING:  # pragma: no cover - 只为类型标注，运行期不 import
    from ..pool import BlockPool

__all__ = ["KvCandidateLedger"]


class KvCandidateLedger:
    """KV 候选块号台账（记账先后有序、可重复记账、读时剔除失效号）。

    用法：::

        tiered = create_tiered_pool(...)
        view = tiered.pool.alloc_on_stream(nbytes, purpose=Purpose.KV_CACHE)
        tiered.candidates.track(view.block_id)      # 这块装着 KV，可作换出候选
        ...
        tiered.candidates.forget(view.block_id)     # 业务侧主动归还时可顺手销账（可选）

    不销账也不会错：读候选时会按池的当前活租约剔除失效号（见 `kv_block_ids`）。
    """

    def __init__(self) -> None:
        #: 块号 -> None；用 dict 保序，重复记账幂等
        self._tracked: dict[int, None] = {}

    def __len__(self) -> int:
        return len(self._tracked)

    def track(self, block_id: int) -> None:
        """记一个可能换出的 KV 块号（幂等）。块号必须是 int（bool 不算）。"""
        if not isinstance(block_id, int) or isinstance(block_id, bool):
            raise InvalidArgument(
                f"候选块号必须是 int，收到 {block_id!r}；台账只记块号，不收租约对象。"
            )
        self._tracked[block_id] = None

    def forget(self, block_id: int) -> None:
        """销掉一个块号（没记过也算成功，幂等）。"""
        self._tracked.pop(block_id, None)

    def tracked(self) -> tuple[int, ...]:
        """台账里记着的块号（按记账先后），**不查池**：失效号也可能还在里面。"""
        return tuple(self._tracked)

    def kv_block_ids(self, pool: BlockPool) -> tuple[int, ...]:
        """给出仍可作候选的块号（按记账先后），顺手剔除已失效的块号。

        「仍可作候选」= 该块号仍是这个池的当前活租约（`pool.block_view` 只认活租约）。
        已归还 / 已换出 / 已隔离 / 不是本池的块号一律剔除并销账 —— 管理器的候选收集
        会逐个 `block_view`，递给它一个失效号只会让它去报 `OwnershipViolation`。
        """
        live: list[int] = []
        for block_id in tuple(self._tracked):
            try:
                pool.block_view(block_id)
            except PoolError:
                # 已不是本池当前活租约：销账，不进候选
                self._tracked.pop(block_id, None)
                continue
            live.append(block_id)
        return tuple(live)
