"""装配层：把池的压力回收、分层存储管理器、搬运后端三段装成一条真实路径。

**接什么**：池侧唯一的反向口「换出回调」（建池时登记）在此登记并消费 —— 池的
`reclaim(..., allow_tier_offload=True)` 经它走到管理器的 `evict`，再由 `TierBackend`
协议面驱动某一家搬运后端接线层。装配层是全仓唯一同时知道「池实例 + 管理器实例 + 某家
搬运后端」的地方；池与管理器的既有语义一行不改。

**依赖方向（单向）**：`assembly` → 池 / 分层管理器 / 搬运后端接线层。
- 池不 import 本包，也不 import 分层存储（池侧不变量 `T-5`，门禁 `tools/check_layering.py`）；
- 管理器不 import 本包、不 import offload 实现（`T-5`）；
- 本包只经池与管理器的**对外口**驱动两者（`reclaim` / `alloc_on_stream` / `evict` /
  `query_tier_*` …），不碰它们的私有账本；
- 芯片分派只在 `assembly/registry.py` 一张表里，而且是按需字符串路径加载（模块顶层
  不 import 任何接线层）；本包其余文件不出现芯片名。

**怎么用**::

    from flagmemory.assembly import create_tiered_pool

    tiered = create_tiered_pool(backend, level2_capacity_bytes=..., base_allocator=alloc)
    tiered.candidates.track(kv_block_id)        # 记下可换出的 KV 块（权宜，见 candidates）
    tiered.pool.reclaim(pressure=PressureLevel.HIGH, allow_tier_offload=True)
    tiered.close()

两件权宜与级三留位的登记处：`decisions/ADR-0054`（指挥台仓）§6.2 / §6.3 / §3.5。
"""

from .budget import (
    AdmissionVerdict,
    BudgetArbitrationReport,
    BudgetArbiter,
    BudgetPolicy,
    BudgetReport,
    BudgetZone,
    create_budget_arbiter,
)
from .candidates import KvCandidateLedger
from .fragmentation import (
    CompactionReport,
    FragmentationController,
    FragmentationPolicy,
    FragmentationReport,
    create_fragmentation_controller,
)
from .registry import (
    REGISTRY_KEY_VERIFICATION,
    TIER_BACKEND_REGISTRY,
    resolve_tier_backend,
)
from .tiered_pool import TieredCloseReport, TieredPool, create_tiered_pool

__all__ = [
    "AdmissionVerdict",
    "BudgetArbitrationReport",
    "BudgetArbiter",
    "BudgetPolicy",
    "BudgetReport",
    "BudgetZone",
    "CompactionReport",
    "FragmentationController",
    "FragmentationPolicy",
    "FragmentationReport",
    "KvCandidateLedger",
    "REGISTRY_KEY_VERIFICATION",
    "TIER_BACKEND_REGISTRY",
    "TieredCloseReport",
    "TieredPool",
    "create_budget_arbiter",
    "create_fragmentation_controller",
    "create_tiered_pool",
    "resolve_tier_backend",
]
