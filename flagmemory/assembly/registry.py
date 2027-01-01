"""芯片分派表：全仓唯一一处「后端标识 ↔ 搬运后端接线层」的对照（装配层侧）。

**为什么只有这一个文件出现芯片名**：管理器本体不许出现按芯片分支（`T-5`），而装配层
要能把「厂商设备后端报出的 `backend_name`」对到某一家的 `TierBackend` 接线层。分派收在
这一张只读表里：`assembly` 包其余文件（`tiered_pool.py` / `candidates.py`）不出现任何
芯片字样，由结构测试钉死；加第五家只改这张表一行，其余四家同构模板不动。

**表里存的是字符串路径，不在模块顶层 import 接线层**：接线层 `backends/<chip>_backend.py`
各自延迟 import 自己的 `offload/<chip>/` 实现，而同一环境里通常只有一套 offload 栈能
导入成功（见 `flagmemory/tiering/__init__.py` 模块头）。这里用 `importlib` 按需加载，
只有真正被选中的那一家才会进 `sys.modules`。

**键的取值现状（ADR-0054 §6.3 / §9「证据到哪说到哪」）**。键取自
`pool.query_capability().backend_name`，而它最终来自设备后端的 `backend.name` ——
全仓没有规范词表，只要求「非空字符串」。下表四个键是照四家接线层构造函数各自登记的
`backend_id` 缺省值抄下来的（`ascend` / `kunlunxin` / `ppu` / `cambricon`）。
**核实状态按键登记，见 `REGISTRY_KEY_VERIFICATION`**（不再有四键共用的总开关）：
`ascend` 已由真卡实测取值核实，其余三键未核实、各自待真卡实读后再翻 —— 不因一家核实
而整批标成已核实。本表的用法仍是「可选便捷口」—— **显式传 `tier_backend` 为主**；
不传时才按 `backend_name` 查表。规范芯片标识字段另提问询给设备上下文方向（ADR-0054 §4 / §6.3）。
"""

from __future__ import annotations

import importlib
from types import MappingProxyType
from typing import Mapping

from ..tiering.manager import TierBackend, TierUnavailable

__all__ = [
    "TIER_BACKEND_REGISTRY",
    "REGISTRY_KEY_VERIFICATION",
    "resolve_tier_backend",
]

#: 后端标识（= `pool.query_capability().backend_name`）→ 「接线层模块:类名」。
#: 键的核实状态按键见下方 `REGISTRY_KEY_VERIFICATION`；值是字符串路径，真正用到哪家才加载哪家。
TIER_BACKEND_REGISTRY: Mapping[str, str] = MappingProxyType(
    {
        "ascend": "flagmemory.tiering.backends.npu_backend:NpuTierBackend",
        "kunlunxin": "flagmemory.tiering.backends.xpu_backend:XpuTierBackend",
        "ppu": "flagmemory.tiering.backends.ppu_backend:PpuTierBackend",
        "cambricon": "flagmemory.tiering.backends.mlu_backend:MluTierBackend",
    }
)

#: 每个键各自的核实状态（`True` = 该键已被真卡上实读的 `backend_name` 证实）。
#: 逐键登记、互不牵连：只核实过一家的键不许带翻别家（ADR-0054 §9）。逐键依据与日期：
#:
#: - `ascend`：**已核实，2027-01-01**。910C（die 3）上经设备上下文真机后端
#:   `runtime.backends.ascend.backend.AscendBackend`（`name == "ascend"`）建桥、建池后，
#:   `pool.query_capability().backend_name` 实读 `"ascend"`，与表里的键一致
#:   （证据集 `ascend-tiering-assembly-4edf347`，见 `reports/INDEX.md` 的装配层真卡验收批次）。
#: - `kunlunxin`：**未核实**（取值仅抄自 `XpuTierBackend` 的 `backend_id` 缺省值）。
#:   待昆仑芯真卡实读 `backend_name` 后再翻。
#: - `ppu`：**未核实**（取值仅抄自 `PpuTierBackend` 的 `backend_id` 缺省值）。
#:   待平头哥真卡实读 `backend_name` 后再翻。
#: - `cambricon`：**未核实**（取值仅抄自 `MluTierBackend` 的 `backend_id` 缺省值）。
#:   待寒武纪真卡实读 `backend_name` 后再翻。
REGISTRY_KEY_VERIFICATION: Mapping[str, bool] = MappingProxyType(
    {
        "ascend": True,
        "kunlunxin": False,
        "ppu": False,
        "cambricon": False,
    }
)


def resolve_tier_backend(backend_id: str) -> TierBackend:
    """按后端标识查表并造一个搬运后端接线层实例。

    未登记的标识 ⇒ 报 `TierUnavailable`，不静默退化成「无后端」（T-11 同口径：分层
    存储显式不可用，池本体照常工作）。造出来的实例按 `backend_id=<查表用的标识>` 构造，
    与四家接线层的构造函数约定一致（关键字 `backend_id`）。
    """
    spec = TIER_BACKEND_REGISTRY.get(backend_id)
    if spec is None:
        known = "、".join(sorted(TIER_BACKEND_REGISTRY))
        raise TierUnavailable(
            f"后端标识 {backend_id!r} 不在装配层注册表里（已登记的键：{known}；"
            "各键的核实状态见 registry.py 的 REGISTRY_KEY_VERIFICATION）。请显式传 "
            "tier_backend，或按该设备后端实际的 backend_name 往表里补一行 —— "
            "不静默退化成「无后端」（T-11 同口径）。"
        )
    module_name, separator, factory_name = spec.partition(":")
    if not separator or not module_name or not factory_name:
        raise TierUnavailable(
            f"注册表里 {backend_id!r} 的值 {spec!r} 不是「模块:工厂名」形式。"
        )
    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name)
    return factory(backend_id=backend_id)
