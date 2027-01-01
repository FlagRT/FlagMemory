"""昇腾装配层「池 ⇄ 分层管理器 ⇄ 真卡搬运后端」端到端真卡用例 —— **要卡**，默认不跑。

覆盖 `tasks/T-070` S4 的七条证据（真卡 910C 单 die）：

1. `create_tiered_pool` 一次装配成功；`registration` 的锁页／批量／搬运粒度三项是实测值，
   降级项如实（声明与探测比对不静默）；
2. 压力回收真触发真换出：`pool.reclaim(pressure=HIGH, allow_tier_offload=True)` 之后，
   级二水位有条目、`used_bytes` 等于换出块的 `tier_bytes`，且 `ReclaimResult.tier_offloaded_bytes`
   与之一致；
3. D2H 字节级一致：级二主机副本与换出前级一内容逐字节相同（比较一律取回主机侧做）；
4. 回读一致：`promote` 回来的新块内容与换出前一致，新旧块号分叉（租约号不复用）；
5. 审计对账：`evicted_bytes == promoted_bytes == tier_bytes`、条目 1/1、`copy_failures == 0`；
6. `close()` 后在途为空、级二残留清单如实、池 `DestroyReport.completed is True`；
7. 零回归（主机全量 + 本文件，另见报告；不进用例）。

真卡池底座（`RealCardBackend` / `RealCardAllocator` / `measure_granularity` / `device_index`
夹具）照抄 `tests/tiering/test_npu_tier_manager_realcard.py` 的同名件，刻意复制而不跨测试
目录 import（对方模块带模块级 skip 守卫，import 即被拉进同一进程的收集逻辑）。差异只有
一处：本文件走装配层 `create_tiered_pool`（建池 + 登记换出回调 + 建管理器 + 挂接一次完成），
搬运后端用真 `NpuTierBackend` 并预先 `bind` 真块表（`gpu_cache` / `cpu_cache` 行号契约
= 池块号，`_row()` 守卫行数）。

跑法（910C 训练镜像一次性容器，目标物理 die <N> 映射进容器后由
`FLAGMEMORY_REALCARD_DEVICE` 指定逻辑号；仓根在 PYTHONPATH 上）：

    docker run --rm --network none \\
        --device /dev/davinci<N> --device /dev/davinci_manager \\
        --device /dev/devmm_svm --device /dev/hisi_hdc \\
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \\
        -v <repo>:/ws:ro -w /ws -e PYTHONPATH=/ws \\
        -e FLAGMEMORY_REALCARD_DEVICE=0 \\
        <910C 现行训练镜像> \\
        python -m pytest -m realcard -p no:cacheprovider \\
        tests/assembly/test_tiered_pool_ascend_realcard.py -v

（若宿主上 16 张 die 全被其它运行中容器映射，非特权显式 `--device` 容器 aclInit 会报
`507899`、`device_count()==0`——旗舰机满配时的已知现场；此时按已登记的 one-shot 偏离
换 `--privileged`（不加 `ASCEND_RT_VISIBLE_DEVICES`，改由 `FLAGMEMORY_REALCARD_DEVICE`
点名目标 die），如本文件于 2027-01-01 执行时所为。跑完核 die 显存回落、容器删净。）
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

_TIERING_TESTS = Path(__file__).resolve().parent.parent / "tiering"
if str(_TIERING_TESTS) not in sys.path:
    sys.path.insert(0, str(_TIERING_TESTS))

from flagmemory.assembly import TieredPool, create_tiered_pool
from flagmemory.caps.backend import EventNotRecorded, MemoryInfo
from flagmemory.caps.capabilities import L0_CAPABILITIES
from flagmemory.pool import (
    OwnershipViolation,
    PoolForm,
    PressureLevel,
    Purpose,
    TierSpec,
    WorkloadType,
)
from flagmemory.tiering.backends.npu_backend import NpuTierBackend
from flagmemory.tiering.manager import PromoteResult, TierPolicy

pytestmark = pytest.mark.realcard

torch = None  # 真卡夹具内才 import

DEVICE_INDEX = int(os.environ.get("FLAGMEMORY_REALCARD_DEVICE", "0"))

#: 缓存张量行数：池租约号是进程级单调发号（不回收复用，设计 2.1），行数给足余量；
#: 本文件独占进程跑（真卡容器一次一文件），实际发号远小于该值
N_CACHE_ROWS = 64


def _row(block_id: int) -> int:
    """昇腾接线层把池块号直接当缓存行下标用（bind 契约）；行数守卫。"""
    assert 0 <= block_id < N_CACHE_ROWS, (
        f"池租约号 {block_id} 超出缓存张量行数 {N_CACHE_ROWS}（测试配置项）"
    )
    return block_id


# ======================================================================
# 池侧真卡底座（照抄 tests/tiering/test_npu_tier_manager_realcard.py 同名件）
# ======================================================================


@dataclass
class RealCardBackend:
    device_index: int = 0
    _recorded: set[int] = field(default_factory=set, repr=False)

    @property
    def name(self) -> str:
        return "realcard-tensor-level"

    def declared_capabilities(self):
        return frozenset(L0_CAPABILITIES)

    def device_memory_info(self, device_index: int = 0) -> MemoryInfo:
        free, total = torch.cuda.mem_get_info(device_index)
        return MemoryInfo(total=int(total), used=int(total - free), free=int(free))

    def current_stream(self, device_index: int = 0) -> Any:
        return torch.cuda.current_stream(device_index)

    def streams_equal(self, left: Any, right: Any) -> bool:
        return left == right

    def validate_stream_device(self, stream: Any, device_index: int) -> None:
        device = getattr(stream, "device", None)
        index = getattr(device, "index", None)
        if index is None or int(index) != int(device_index):
            raise ValueError(
                f"流对象 {stream!r} 无法确认属于设备 {device_index}"
                f"（读到的 device={device!r}）"
            )

    def create_event(self, device_index: int = 0) -> Any:
        return torch.cuda.Event()

    def record_event(self, event: Any, stream: Any) -> None:
        event.record(stream)
        self._recorded.add(id(event))

    def query_event(self, event: Any) -> bool:
        if id(event) not in self._recorded:
            raise EventNotRecorded("事件未 record 就查询（该栈原生误报已完成）。")
        return bool(event.query())

    def synchronize_event(self, event: Any, timeout_s: float) -> bool:
        raise AssertionError("池不该在屏障里调有界同步（I-11）")


@dataclass
class RealCardAllocator:
    device_index: int = 0
    live: dict[int, Any] = field(default_factory=dict, repr=False)
    _next: int = field(default=1, repr=False)

    def allocate(self, nbytes: int, device_index: int = 0, *, stream: Any) -> Any:
        try:
            with torch.cuda.stream(stream):
                tensor = torch.empty(
                    nbytes, dtype=torch.int8, device=f"cuda:{device_index}"
                )
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise MemoryError(str(exc)) from exc
            raise
        key = self._next
        self._next += 1
        self.live[key] = tensor
        return ("tensor", key, nbytes)

    def release(self, base_ref: Any) -> None:
        key = base_ref[1]
        if key not in self.live:
            raise RuntimeError(f"底座引用 {base_ref} 不在底座的在世表里")
        del self.live[key]


def measure_granularity(device_index: int, probe_bytes: int = 1) -> tuple[int, int]:
    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved(device_index)
    probe = torch.empty(probe_bytes, dtype=torch.int8, device=f"cuda:{device_index}")
    after = torch.cuda.memory_reserved(device_index)
    del probe
    torch.cuda.empty_cache()
    grain = max(after - before, 0)
    if grain <= 0:
        pytest.skip("量不到底座块粒度（预留量没涨），须改用显式档位配置项")
    return grain, grain


# ======================================================================
# 夹具
# ======================================================================


@pytest.fixture(scope="module")
def device_index() -> int:
    global torch
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_npu")
    transfer = pytest.importorskip("torch_npu.contrib.transfer_to_npu")
    if not torch.cuda.is_available():
        if hasattr(transfer, "transfer_to_npu"):
            transfer.transfer_to_npu()
    if not torch.cuda.is_available():
        pytest.skip("transfer_to_npu 档未生效：torch.cuda 未重映射到 NPU（真卡栈缺件）")
    if not torch.npu.is_available() or torch.npu.device_count() <= DEVICE_INDEX:
        pytest.skip(f"这台机器上取不到 {DEVICE_INDEX} 号 NPU")
    torch.npu.set_device(DEVICE_INDEX)
    return DEVICE_INDEX


@pytest.fixture(scope="module")
def measured_tier_spec(device_index: int) -> TierSpec:
    minimum, recommended = measure_granularity(device_index)
    return TierSpec(base_bytes=recommended, step_bytes=minimum, tier_count=8)


@dataclass
class RealCardHarness:
    """装配句柄 + 真昇腾接线层 + 两侧块表（用例要读回主机侧做逐字节比较）。"""

    tiered: TieredPool
    adapter: NpuTierBackend
    gpu: Any
    cpu: Any
    block_bytes: int


@pytest.fixture
def harness(device_index: int, measured_tier_spec: TierSpec) -> RealCardHarness:
    """一次真卡装配：池（张量级真卡底座）+ 真 `NpuTierBackend`（bind 真块表）+ 管理器。"""
    dev = torch.device(f"npu:{DEVICE_INDEX}")
    block_bytes = measured_tier_spec.base_bytes
    gpu = torch.zeros(N_CACHE_ROWS, block_bytes, dtype=torch.int8, device=dev)
    cpu = torch.zeros(N_CACHE_ROWS, block_bytes, dtype=torch.int8, pin_memory=True)
    adapter = NpuTierBackend()
    adapter.bind(
        {"layer.kv": gpu},
        {"layer.kv": cpu},
        dev,
        torch.npu.Stream(),
        torch.npu.Stream(),
        block_bytes=block_bytes,
    )
    adapter.gpu_cache = gpu
    adapter.cpu_cache = cpu
    backend = RealCardBackend(device_index=DEVICE_INDEX)
    adapter.backend_id = backend.name  # 与池的 backend_name 对齐（管理器建期会核）
    total = int(torch.cuda.mem_get_info(DEVICE_INDEX)[1])
    tiered = create_tiered_pool(
        backend,
        device_index=DEVICE_INDEX,
        form=PoolForm.TENSOR,
        workload=WorkloadType.GENERATIVE,
        base_allocator=RealCardAllocator(device_index=DEVICE_INDEX),
        tier_spec=measured_tier_spec,
        level2_capacity_bytes=total * 2,  # T-8：级二容量须大于级一池容量
        policy=TierPolicy(
            h_dev=0.5,
            h_eng=0.5,
            l_dev=0.0,
            l_eng=0.0,
            hysteresis_n=1,
            cooldown_s=0.05,
            min_residency_s=0.05,
        ),
        tier_backend=adapter,
    )
    try:
        yield RealCardHarness(
            tiered=tiered, adapter=adapter, gpu=gpu, cpu=cpu, block_bytes=block_bytes
        )
    finally:
        if not tiered.pool.destroyed:
            try:
                tiered.close(timeout_s=10.0)
            except Exception:
                try:
                    tiered.pool.destroy_pool()
                except Exception:
                    pass
        adapter.shutdown()
        torch.npu.empty_cache()


def _write_pattern(harness: RealCardHarness, block_id: int) -> Any:
    """级一放进已知内容（真实 KV 块的确定性字节形态）。

    本栈 aclnnArange 不支持 DT_INT8 输出（2026-11-08 910C 真卡实测）—— 主机侧
    int32 构造再 cast，与 `test_npu_tier_manager_realcard.py` 同款路线，判据不变。
    """
    pattern = torch.arange(harness.block_bytes, dtype=torch.int32).to(torch.int8)
    harness.adapter.gpu_cache[_row(block_id)].copy_(
        pattern.to(device=harness.gpu.device)
    )
    torch.npu.synchronize()
    return pattern.clone()


# ======================================================================
# 用例
# ======================================================================


def test_装配一次成功_注册结论三项实测值如实(harness: RealCardHarness):
    """证据 1：`create_tiered_pool` 真卡一次装配成功；registration 三项实测 + 降级如实。"""
    tiered = harness.tiered
    assert tiered.manager is not None and tiered.manager_error is None
    reg = tiered.registration
    assert reg is not None
    assert reg.backend_id == tiered.pool.query_capability().backend_name
    # 粒度：bind 后由 connector 推导（= 本文件量到的基档），不是未 bind 的实例登记值
    assert reg.declared.transfer_granularity_bytes == harness.block_bytes
    assert reg.probed.transfer_granularity_bytes == harness.block_bytes
    # 锁页：注册时实锁探测；批量搬运原语：昇腾登记事实 = 无
    assert reg.probed.supports_pinned is True
    assert reg.probed.has_batch_copy is False
    # 声明与实测比对无降级项（有则如实列出，不静默）
    assert reg.degradations == ()
    # 装配完成：换出回调已接线；级三留位恒假
    assert tiered.pool.query_capability().tier_offload_wired is True
    assert tiered.manager.query_tier_capability().tier3_backend_registered is False

    # 实测值留痕（-s 时进日志，供报告与证据归档引用）
    print("device_index:", DEVICE_INDEX)
    print("block_bytes:", harness.block_bytes)
    print("backend_name:", tiered.pool.query_capability().backend_name)
    print("registration:", reg)


def test_压力回收触发换出_回读一致_审计对账_关闭干净(harness: RealCardHarness):
    """证据 2–6：一条链走通 —— 压力回收 → 管理器决策 → 真卡搬运 → 回读 → 对账 → 关闭。"""
    tiered = harness.tiered
    adapter = harness.adapter
    pool = tiered.pool
    manager = tiered.manager
    assert manager is not None

    kv = pool.alloc_on_stream(harness.block_bytes, purpose=Purpose.KV_CACHE)
    tier_bytes = kv.tier_bytes
    assert tier_bytes == harness.block_bytes
    expected = _write_pattern(harness, kv.block_id)
    tiered.candidates.track(kv.block_id)

    # —— 证据 2：压力回收真触发真换出（装配层壳 → 管理器 evict → 真卡搬运）——
    result = pool.reclaim(pressure=PressureLevel.HIGH, allow_tier_offload=True)
    assert result.tier_offloaded_bytes == tier_bytes
    assert result.tier_offloaded_bytes > 0
    watermark = manager.query_tier_watermark()
    assert watermark.level2.entry_count == 1
    assert watermark.level2.used_bytes == tier_bytes
    with pytest.raises(OwnershipViolation):
        pool.block_view(kv.block_id)  # 账本先行：换出确认后旧租约失效

    # —— 证据 3：D2H 字节级一致（级二主机副本 vs 换出前级一内容，主机侧比较）——
    assert torch.equal(adapter.cpu_cache[_row(kv.block_id)].cpu(), expected)

    # —— 证据 4：回读一致 + 新旧块号分叉（租约号不复用）——
    outcome = manager.promote(f"b{kv.block_id}")
    assert isinstance(outcome, PromoteResult)
    assert outcome.block_id != kv.block_id
    assert outcome.nbytes == tier_bytes
    assert outcome.kept_tier2_copy is False
    pool.block_view(outcome.block_id)  # 新租约已生效（交给调用方）
    torch.npu.synchronize()
    assert torch.equal(
        adapter.gpu_cache[_row(outcome.block_id)].cpu(), expected
    )
    watermark_after_promote = manager.query_tier_watermark()
    assert watermark_after_promote.level2.entry_count == 0

    # —— 证据 5：审计对账 ——
    audit = manager.query_tier_audit()
    assert audit.evicted_bytes == audit.promoted_bytes == tier_bytes
    assert audit.evicted_entries == audit.promoted_entries == 1
    assert audit.copy_failures == 0

    # —— 证据 6：close() 后在途为空、级二残留清单如实、池 DestroyReport.completed 为真 ——
    assert manager.query_transfers() == ()
    pool.free_block(outcome.block_id)
    pool.drain_stream(timeout_s=5.0)
    report = tiered.close(timeout_s=10.0)
    assert report.tier is not None
    assert report.tier.in_flight == ()
    assert report.tier.timed_out is False
    assert report.tier.residual_entries == ()
    assert report.pool.completed is True
    assert manager.destroyed is True
    assert pool.destroyed is True

    # 实测值留痕（-s 时进日志，供报告与证据归档引用）
    print("kv block_id:", kv.block_id, "tier_bytes:", tier_bytes)
    print("reclaim:", result)
    print("tier watermark after reclaim:", watermark)
    print("promote:", outcome)
    print("tier audit:", audit)
    print("tier watermark after promote:", watermark_after_promote)
    print("close report:", report)
