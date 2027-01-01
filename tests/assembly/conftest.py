"""装配层用例的夹具：真池本体（假设备后端）+ 假搬运后端 + 装配口。

池用 `tests/pool/fakes.py` 的 `CompletingBackend`（record 即完成，L0+L1 声明），
搬运后端用 `tests/tiering/tier_fakes.py` 的 `FakeTierBackend`（主机内存字典模拟级二）；
路径注入法与 `tests/tiering/conftest.py` 同款。全部主机可跑，零真卡。

几何与分层存储用例一致：设备侧假显存 4 MiB（8 块 × 512 KiB 基档），级二假容量 8 MiB
（容纳 16 个基档块，满足 T-8「级二容量 > 级一池容量」）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 复用池与分层用例的假件（两个文件刻意是普通模块而不是 conftest）
_TESTS = Path(__file__).resolve().parent.parent
for _dir in (_TESTS / "pool", _TESTS / "tiering"):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

from fakes import TEST_BASE_BYTES, CompletingBackend  # noqa: E402
from tier_fakes import FakeTierBackend  # noqa: E402

from flagmemory.assembly import TieredPool, create_tiered_pool  # noqa: E402
from flagmemory.caps.capabilities import L0_CAPABILITIES, L1_CAPABILITIES  # noqa: E402
from flagmemory.pool import PoolForm, Purpose, TierSpec, WorkloadType  # noqa: E402
from flagmemory.tiering.manager import TierPolicy  # noqa: E402

#: 设备侧假显存 4 MiB（8 块 × 512 KiB 基档）；级二容量必须大于它（T-8）
DEVICE_TOTAL = 4 << 20
#: 级二假容量：设备总量的一倍（8 MiB，容纳 16 个基档块）
LEVEL2_CAP = DEVICE_TOTAL * 2
BLOCK_BYTES = TEST_BASE_BYTES  # 512 KiB
N_BLOCKS = DEVICE_TOTAL // BLOCK_BYTES  # 8

DEFAULT_POLICY = TierPolicy(
    h_dev=0.5,
    h_eng=0.7,
    l_dev=0.2,
    l_eng=0.2,
    hysteresis_n=1,
    cooldown_s=0.05,
    min_residency_s=0.05,
    budget_bytes=64 << 20,
    budget_window_s=1.0,
    backoff_trigger_max=3,
)

TIER_SPEC = TierSpec(base_bytes=BLOCK_BYTES, step_bytes=4096, tier_count=6)


def make_device_backend(*, name: str = "kunlunxin-like") -> CompletingBackend:
    """假设备后端（L0 + L1 全声明 ⇒ 句柄形态可建池，事件立刻完成）。"""
    return CompletingBackend(
        name=name,
        declared=frozenset(L0_CAPABILITIES | L1_CAPABILITIES),
        total_bytes=DEVICE_TOTAL,
    )


def alloc_kv_blocks(pool, tier_backend: FakeTierBackend, count: int):
    """铺 count 个 KV 缓存块（铺满设备侧即双指标到高位），并把假内容放进级一模拟。"""
    blocks = [
        pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE) for _ in range(count)
    ]
    for i, view in enumerate(blocks):
        tier_backend.device_blocks[view.block_id] = (
            f"kv-payload-{i}".encode() * (BLOCK_BYTES // 16)
        )
    return blocks


@pytest.fixture
def device_backend() -> CompletingBackend:
    return make_device_backend()


@pytest.fixture
def tier_backend() -> FakeTierBackend:
    return FakeTierBackend()


@pytest.fixture
def tiered(device_backend: CompletingBackend, tier_backend: FakeTierBackend) -> TieredPool:
    """装配好的句柄：池（句柄形态）+ 管理器 + 假搬运后端。"""
    return create_tiered_pool(
        device_backend,
        form=PoolForm.HANDLE,
        workload=WorkloadType.GENERATIVE,
        tier_spec=TIER_SPEC,
        level2_capacity_bytes=LEVEL2_CAP,
        policy=DEFAULT_POLICY,
        tier_backend=tier_backend,
    )
