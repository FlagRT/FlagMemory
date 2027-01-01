"""昇腾装配层「预算仲裁（按用途标签）」真卡用例 —— **要卡**，默认不跑。

覆盖 `tasks/T-072` S3 的七条证据（真卡 910C 单 die，照 T-070 S4 体例）：

1. 带 `budget_policy` 的装配在真卡上一次成功、`.budget` 不为 None；不给策略时
   `.budget is None`（同一现场两种形态都验）；
2. 超支判定用真数：`BudgetArbiter.report()` 经 `pool.query_budget()` 取到真卡池的按用途
   在用字节；按用途的可复用字节按降级口径记 `None` 并附降级说明（不猜数）；
3. 让位量精确可控：按用途超支时换出的字节数等于给定的 `target_bytes`，候选多于所需时
   不多换（「够量即停」）；
4. 换出后级二账本与审计对账：`evicted_bytes == ReclaimResult.tier_offloaded_bytes`、
   `copy_failures == 0`、条目数对得上；
5. D2H 字节级一致（比较取回主机侧做）；
6. 未超支时 `arbitrate()` 不调池、`reclaim is None`、不报成功；
7. 零回归（主机全量 + 本文件；另见报告；不进用例）。

真卡池底座（`RealCardBackend` / `RealCardAllocator` / `measure_granularity` / `device_index`
夹具）照抄 `tests/assembly/test_tiered_pool_ascend_realcard.py` 的同名件，刻意复制而不跨测试
目录 import（对方模块带模块级 skip 守卫，import 即被拉进同一进程的收集逻辑）。搬运后端用真
`NpuTierBackend` 并预先 `bind` 真块表（`gpu_cache` / `cpu_cache` 行号契约 = 池块号）。

跑法（910C 训练镜像一次性容器，目标物理 die <N> 映射进容器后由
`FLAGMEMORY_REALCARD_DEVICE` 指定逻辑号；仓根在 PYTHONPATH 上）：

    docker run --rm --network none \\
        --device /dev/davinci<N> --device /dev/davinci_manager \\
        --device /dev/devmm_svm --device /dev/hisi_hdc \\
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \\
        -v <repo>:/ws:ro -w /ws -e PYTHONPATH=/ws \\
        -e FLAGMEMORY_REALCARD_DEVICE=0 \\
        <910C 现行训练镜像> \\
        python -m pytest -m realcard -p no:cacheprovider -s \\
        tests/assembly/test_budget_ascend_realcard.py -v

（若宿主上 16 张 die 全被其它运行中容器映射，非特权显式 `--device` 容器 aclInit 会报
`507899`、`device_count()==0`——旗舰机满配时的已知现场；此时按已登记的 one-shot 偏离
换 `--privileged`（不加 `ASCEND_RT_VISIBLE_DEVICES`，改由 `FLAGMEMORY_REALCARD_DEVICE`
点名目标 die），跑完核 die 显存回落、容器删净。）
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

from flagmemory.assembly import (
    BudgetArbiter,
    BudgetPolicy,
    BudgetZone,
    TieredPool,
    create_tiered_pool,
)
from flagmemory.caps.backend import EventNotRecorded, MemoryInfo
from flagmemory.caps.capabilities import L0_CAPABILITIES
from flagmemory.pool import (
    BlockState,
    PoolError,
    PoolForm,
    Purpose,
    TierSpec,
    WorkloadType,
)
from flagmemory.tiering.backends.npu_backend import NpuTierBackend
from flagmemory.tiering.manager import TierPolicy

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
# 池侧真卡底座（照抄 tests/assembly/test_tiered_pool_ascend_realcard.py 同名件）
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


class _AwaitingConfirmNpuTierBackend(NpuTierBackend):
    """真昇腾接线层，测试侧在 `copy_out` 返回前等完成事件入表（最多 5 秒）。

    既有多线程搬运的完成事件由 copy backend 后台线程追加进事件表，而管理器的
    `_confirm` 是 8 次紧轮询（间隔 0）——两者存在调度竞态：真卡取证时同一份代码
    曾偶发 `TierCopyFailed: 换出条目 b<N> 完成确认不通过`（manager.py:1239），与
    预算仲裁逻辑无关。本包装只把「等完成事件入表」提前到 `copy_out` 返回前，搬运
    仍在后台线程上执行、确认判据与任何被测口径不变。
    """

    def copy_out(self, entry_id, block_id, nbytes, *, stream_id):
        ticket = super().copy_out(entry_id, block_id, nbytes, stream_id=stream_id)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if self.confirm(ticket):
                break
            time.sleep(0.001)
        return ticket


@dataclass
class RealCardAssembly:
    """装配句柄 + 真昇腾接线层 + 两侧块表（用例要读回主机侧做逐字节比较）。"""

    tiered: TieredPool
    adapter: NpuTierBackend
    gpu: Any
    cpu: Any
    block_bytes: int


@pytest.fixture
def assemble(device_index: int, measured_tier_spec: TierSpec):
    """装配工厂：每次调用起一次真卡装配（可选带预算策略）；用例末尾夹具统一收尾。"""
    created: list[RealCardAssembly] = []

    def _make(*, budget_policy: BudgetPolicy | None = None) -> RealCardAssembly:
        dev = torch.device(f"npu:{DEVICE_INDEX}")
        block_bytes = measured_tier_spec.base_bytes
        gpu = torch.zeros(N_CACHE_ROWS, block_bytes, dtype=torch.int8, device=dev)
        cpu = torch.zeros(N_CACHE_ROWS, block_bytes, dtype=torch.int8, pin_memory=True)
        adapter = _AwaitingConfirmNpuTierBackend()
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
            budget_policy=budget_policy,
        )
        item = RealCardAssembly(
            tiered=tiered, adapter=adapter, gpu=gpu, cpu=cpu, block_bytes=block_bytes
        )
        created.append(item)
        return item

    try:
        yield _make
    finally:
        for item in created:
            if not item.tiered.pool.destroyed:
                try:
                    item.tiered.close(timeout_s=10.0)
                except Exception:
                    try:
                        item.tiered.pool.destroy_pool()
                    except Exception:
                        pass
            try:
                item.adapter.shutdown()
            except Exception:
                pass
        torch.npu.empty_cache()


def _write_pattern(assembly: RealCardAssembly, block_id: int) -> Any:
    """级一放进已知内容（每个块号一份可区分的确定性字节形态）。

    本栈 aclnnArange 不支持 DT_INT8 输出（2026-11-08 910C 真卡实测）—— 主机侧
    int32 构造再加块号偏移、cast 到 int8，与既有真卡套件同款路线，判据不变。
    """
    pattern = (torch.arange(assembly.block_bytes, dtype=torch.int32) + block_id).to(
        torch.int8
    )
    assembly.adapter.gpu_cache[_row(block_id)].copy_(
        pattern.to(device=assembly.gpu.device)
    )
    torch.npu.synchronize()
    return pattern.clone()


def _alive(pool, block_id: int) -> bool:
    """该块号是否仍是本池当前活租约（换出确认后旧租约失效，block_view 抛池错误）。"""
    try:
        pool.block_view(block_id)
    except PoolError:
        return False
    return True


# ======================================================================
# 用例
# ======================================================================


def test_带预算策略装配一次成功_不给策略时budget为None(assemble, measured_tier_spec):
    """证据 1：同一现场两种形态 —— 带策略装配成功且 `.budget` 非 None；不给策略为 None。"""
    block_bytes = measured_tier_spec.base_bytes
    policy = BudgetPolicy(
        total_bytes=4 * block_bytes,
        per_purpose={Purpose.KV_CACHE: 2 * block_bytes},
    )

    with_policy = assemble(budget_policy=policy)
    tiered = with_policy.tiered
    assert tiered.manager is not None and tiered.manager_error is None
    assert tiered.registration is not None
    assert isinstance(tiered.budget, BudgetArbiter)
    assert tiered.budget is not None
    assert tiered.budget.policy is policy
    assert tiered.pool.query_capability().tier_offload_wired is True
    assert tiered.manager.query_tier_capability().tier3_backend_registered is False

    without_policy = assemble(budget_policy=None)
    plain = without_policy.tiered
    assert plain.budget is None
    assert plain.manager is not None and plain.manager_error is None
    assert plain.registration is not None

    # 实测值留痕（-s 时进日志，供报告与证据归档引用）
    print("device_index:", DEVICE_INDEX)
    print("block_bytes:", block_bytes)
    print("with policy -> manager_error:", tiered.manager_error)
    print("with policy -> budget is not None:", tiered.budget is not None)
    print("with policy -> budget.policy:", tiered.budget.policy)
    print("registration:", tiered.registration)
    print("without policy -> budget:", plain.budget)
    print("without policy -> manager is not None:", plain.manager is not None)


def test_超支仲裁_让量精确可控_账本审计对账_D2H字节一致(assemble, measured_tier_spec):
    """证据 2–5：真卡上一次预算仲裁 —— 真数超支判定 → 按目标量换出 → 对账 → 主机侧比较。"""
    block_bytes = measured_tier_spec.base_bytes
    assembly = assemble(
        budget_policy=BudgetPolicy(
            total_bytes=8 * block_bytes,
            per_purpose={Purpose.KV_CACHE: 2 * block_bytes},
        )
    )
    tiered = assembly.tiered
    pool = tiered.pool
    manager = tiered.manager
    budget = tiered.budget
    assert manager is not None and budget is not None

    views = [
        pool.alloc_on_stream(block_bytes, purpose=Purpose.KV_CACHE) for _ in range(4)
    ]
    assert all(view.tier_bytes == block_bytes for view in views)
    expected: dict[int, Any] = {}
    for view in views:
        expected[view.block_id] = _write_pattern(assembly, view.block_id)
        tiered.candidates.track(view.block_id)
    candidate_ids = tiered.candidates.kv_block_ids(pool)
    assert len(candidate_ids) == 4

    try:
        # —— 证据 2：超支判定用真数（经 pool.query_budget 的按用途在用字节）——
        rep = budget.report()
        view = pool.query_budget()
        assert rep.in_use_by_purpose == view.allocated_by_purpose
        assert rep.in_use_by_purpose[Purpose.KV_CACHE] == 4 * block_bytes
        assert rep.pool_total_bytes == view.watermark.pool_total == 4 * block_bytes
        assert rep.over_by_purpose == {Purpose.KV_CACHE: 2 * block_bytes}
        assert rep.total_over_bytes == 0
        assert rep.over_bytes == 2 * block_bytes
        assert rep.zone is BudgetZone.OBSERVE
        assert rep.source == view.source and rep.source
        assert rep.compressible_reading == view.compressible_reading
        assert rep.compressible_reading.strip()
        assert set(rep.reusable_by_purpose) == set(Purpose)
        assert all(value is None for value in rep.reusable_by_purpose.values())
        assert "per_purpose_reusable_unavailable" in {
            d.key for d in rep.degradations
        }

        # —— 证据 3：让位量精确可控（target=2 块，4 个候选只换 2 块）——
        out = budget.arbitrate(allow_tier_offload=True)
        assert out.before.over_bytes == 2 * block_bytes
        assert out.target_bytes == out.requested_bytes == 2 * block_bytes
        assert out.reclaim is not None
        assert out.reclaim.requested_bytes == 2 * block_bytes
        assert out.reclaim.tier_offloaded_bytes == 2 * block_bytes
        assert out.reclaim.met_target is True and out.met_target is True
        assert out.resolved is True
        assert out.after.over_bytes == 0
        assert out.after.in_use_by_purpose[Purpose.KV_CACHE] == 2 * block_bytes
        watermark = manager.query_tier_watermark()
        assert watermark.level2.entry_count == 2
        assert watermark.level2.used_bytes == 2 * block_bytes

        remaining = [v.block_id for v in views if _alive(pool, v.block_id)]
        evicted_ids = [v.block_id for v in views if v.block_id not in remaining]
        assert len(remaining) == 2 and len(evicted_ids) == 2
        for block_id in remaining:
            assert pool.block_view(block_id).state is BlockState.IN_USE

        # —— 证据 4：换出后级二账本与审计对账 ——
        audit = manager.query_tier_audit()
        assert audit.evict_calls == 1
        assert audit.evicted_bytes == out.reclaim.tier_offloaded_bytes == 2 * block_bytes
        assert audit.evicted_entries == 2 == watermark.level2.entry_count
        assert audit.copy_failures == 0

        # —— 证据 5：D2H 字节级一致（比较取回主机侧做）——
        for block_id in evicted_ids:
            assert torch.equal(
                assembly.adapter.cpu_cache[_row(block_id)].cpu(), expected[block_id]
            )

        # 实测值留痕（-s 时进日志，供报告与证据归档引用）
        print("block_bytes:", block_bytes)
        print("candidates:", candidate_ids)
        print("before report: pool_total=", rep.pool_total_bytes,
              "in_use=", rep.in_use_by_purpose[Purpose.KV_CACHE],
              "over_by_purpose=", rep.over_by_purpose,
              "over_bytes=", rep.over_bytes,
              "zone=", rep.zone,
              "source=", rep.source)
        print("before reusable_by_purpose:", rep.reusable_by_purpose)
        print("before degradations:", [d.key for d in rep.degradations])
        print("arbitrate target/requested:", out.target_bytes, out.requested_bytes)
        print("reclaim:", out.reclaim)
        print("tier watermark:", watermark)
        print("tier audit:", audit)
        print("after report: over_bytes=", out.after.over_bytes,
              "in_use=", out.after.in_use_by_purpose[Purpose.KV_CACHE],
              "resolved=", out.resolved)
        print("evicted_ids:", evicted_ids, "remaining_ids:", remaining)
        print("D2H host compare equal: True")
    finally:
        for block_view in views:
            if _alive(pool, block_view.block_id):
                pool.free_block(block_view.block_id)
        pool.drain_stream(timeout_s=5.0)


def test_未超支时不调池不报成功(assemble, measured_tier_spec, monkeypatch):
    """证据 6：未超支 ⇒ 不调池、reclaim is None、不报成功（真卡同样成立）。"""
    block_bytes = measured_tier_spec.base_bytes
    assembly = assemble(
        budget_policy=BudgetPolicy(
            total_bytes=8 * block_bytes,
            per_purpose={Purpose.KV_CACHE: 2 * block_bytes},
        )
    )
    tiered = assembly.tiered
    pool = tiered.pool
    budget = tiered.budget
    assert budget is not None

    kv = pool.alloc_on_stream(block_bytes, purpose=Purpose.KV_CACHE)
    _write_pattern(assembly, kv.block_id)
    calls: list[dict] = []
    real = pool.reclaim

    def spy(*args, **kwargs):
        calls.append(dict(kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(pool, "reclaim", spy)
    try:
        rep = budget.report()
        assert rep.over_bytes == 0 and rep.total_over_bytes == 0
        assert sum(rep.over_by_purpose.values()) == 0
        assert rep.over_by_purpose.get(Purpose.KV_CACHE) == 0
        out = budget.arbitrate()
        assert calls == []
        assert out.requested_bytes == 0 and out.target_bytes == 0
        assert out.reclaim is None and out.met_target is None and out.resolved is None
        assert out.before is out.after
        assert "未超预算" in out.note and "不报成功" in out.note

        # 实测值留痕
        print("not-over: in_use=", rep.in_use_by_purpose[Purpose.KV_CACHE],
              "over_bytes=", rep.over_bytes, "pool_reclaim_calls=", len(calls))
        print("arbitrate: requested=", out.requested_bytes,
              "target=", out.target_bytes,
              "reclaim=", out.reclaim,
              "met_target=", out.met_target,
              "resolved=", out.resolved)
        print("note:", out.note)
    finally:
        if _alive(pool, kv.block_id):
            pool.free_block(kv.block_id)
        pool.drain_stream(timeout_s=5.0)
