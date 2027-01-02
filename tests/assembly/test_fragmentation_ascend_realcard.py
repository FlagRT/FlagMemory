"""昇腾装配层「碎片整理（独立入口）」真卡用例 —— **要卡**，默认不跑。

覆盖 `tasks/T-074` S3 的七条证据（真卡 910C 单 die，照 T-070 S4 / T-072 S3 体例）：

1. 带 `compact_policy` 的装配在真卡上一次成功、`.compactor` 不为 None；不给策略时
   `.compactor is None`（同一现场两种形态都验）；
2. **失败→成功**：同一请求先因可复用块占着底座、请求档没有空闲块而分配不成
   （`CapacityExhausted`），整理后同一请求成功且可取回；
3. **底座在管字节真实下降**：整理前后底座在管字节（底座在册活张量字节 + 设备显存
   `memory_allocated`）与池持有字节（`watermark.pool_total`）的实测对照，下降量等于
   交回的可复用块字节（`returned_bytes`）；
4. **不误伤**：在用块在整理前后 `block_view` 返回的租约逐字段相等（不抛
   `OwnershipViolation`）、`access_block` 仍可取回、归属校验仍通过；待回收块在整理前后
   一个不少（审计 `pending_depth`、水位 `pool_pending` 前后不变，在世块数只少被交回的
   可复用块）。**如实注记**：池的 `free_block` 归还时就撤销租约（`ledger.revoke`），
   `block_view`/`ledger.require_live` 只认「在用」租约，所以待回收块在整理前就查不到
   `block_view`（抛 `OwnershipViolation`）；用例验的是**整理前后该状态逐字不变**
   （整理不是造成它不可查的原因，也没有把待回收块交回或隔离）；
5. **二次扫描幂等如实**：紧接着再整理一次，按池的 `I-10` 如实返回「无改善」
   （`action == "none"`、`improved is False`、note 含「无改善」），不把空操作报成成功；
6. **保留水线按整档粒度**：给一个 `keep_reusable_bytes`，验证它按整档执行（宁可多留、
   不把复用命中清空），`degradations` 里如实带 `keep_line_per_tier_granularity` 一条；
7. 零回归（主机全量 + 本文件；另见报告；不进用例）。

真卡池底座（`RealCardBackend` / `RealCardAllocator` / `measure_granularity` / `device_index`
夹具）照抄 `tests/assembly/test_budget_ascend_realcard.py` 的同名件，刻意复制而不跨测试
目录 import。搬运接线层用真 `NpuTierBackend` 并预先 `bind` 真块表（`gpu_cache` / `cpu_cache`
行号契约 = 池块号）；本文件不做任何换出/换入，整理动作只有「可复用块交回底座」。

**底座容量封顶（测试侧现场条件，如实）**：真卡单 die 可用显存 64 GiB（该 die 上另有他人
残留占用），一次性占满有伤及他人进程的风险。为造出「底座给不出新块」的真实失败，底座用
`CappedRealCardAllocator`（`RealCardAllocator` 的子类）：底层分配/释放仍是真卡真张量，
只对「底座在管字节」加一条测试侧上限（超上限抛 `MemoryError`，池照既有路径转
`CapacityExhausted`）。

跑法（910C 训练镜像一次性容器；仓根在 PYTHONPATH 上；目标 die 由
`FLAGMEMORY_REALCARD_DEVICE` 点名）：

    docker run --rm --network none --privileged \\
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \\
        -v <repo>:/ws:ro -w /ws -e PYTHONPATH=/ws \\
        -e FLAGMEMORY_REALCARD_DEVICE=3 \\
        <910C 现行训练镜像> \\
        python -m pytest -m realcard -p no:cacheprovider -s \\
        tests/assembly/test_fragmentation_ascend_realcard.py -v

（910c-11 十六张 die 全被其他运行中容器显式映射时，非特权显式 `--device` 容器 aclInit 报
507899、`device_count()==0`；该现场按已登记的 one-shot 偏离用 `--privileged` 一次性容器
点名目标 die，不加 `ASCEND_RT_VISIBLE_DEVICES`。跑完核 die 显存回落、容器删净。）
"""

from __future__ import annotations

import gc
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

_TIERING_TESTS = Path(__file__).resolve().parent.parent / "tiering"
if str(_TIERING_TESTS) not in sys.path:
    sys.path.insert(0, str(_TIERING_TESTS))

from flagmemory.assembly import (
    FragmentationController,
    FragmentationPolicy,
    TieredPool,
    create_tiered_pool,
)
from flagmemory.caps.backend import EventNotRecorded, MemoryInfo
from flagmemory.caps.capabilities import L0_CAPABILITIES
from flagmemory.pool import (
    BlockState,
    CapacityExhausted,
    OwnershipViolation,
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
# 池侧真卡底座（照抄 tests/assembly/test_budget_ascend_realcard.py 同名件）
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


@dataclass
class CappedRealCardAllocator(RealCardAllocator):
    """真卡底座分配器 + 测试侧的「底座在管字节」上限（0 = 不封顶）。

    分配/释放仍是真卡真张量（设备显存真实增减）；只在其上多一条在管字节上限：
    超过上限时抛 `MemoryError`，池按既有路径转 `CapacityExhausted`。
    """

    cap_bytes: int = 0

    @property
    def used_bytes(self) -> int:
        """底座在管的活张量字节合计（底座在册的每个真张量的 nbytes 之和）。"""
        return sum(int(t.nbytes) for t in self.live.values())

    def allocate(self, nbytes: int, device_index: int = 0, *, stream: Any) -> Any:
        if self.cap_bytes and self.used_bytes + int(nbytes) > self.cap_bytes:
            raise MemoryError(
                f"底座在管字节上限：已管 {self.used_bytes} + 本次 {nbytes} "
                f"超过上限 {self.cap_bytes}（测试侧封顶）"
            )
        return super().allocate(nbytes, device_index=device_index, stream=stream)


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
class RealCardAssembly:
    """装配句柄 + 真昇腾接线层 + 真卡底座分配器（用例要读底座在管字节）。"""

    tiered: TieredPool
    adapter: NpuTierBackend
    allocator: CappedRealCardAllocator
    gpu: Any
    cpu: Any
    block_bytes: int


@pytest.fixture
def assemble(device_index: int, measured_tier_spec: TierSpec):
    """装配工厂：每次起一次真卡装配（可带整理策略 / 底座上限）；用例末尾夹具统一收尾。"""
    created: list[RealCardAssembly] = []

    def _make(
        *,
        compact_policy: FragmentationPolicy | None = None,
        cap_bytes: int = 0,
    ) -> RealCardAssembly:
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
        allocator = CappedRealCardAllocator(
            device_index=DEVICE_INDEX, cap_bytes=cap_bytes
        )
        total = int(torch.cuda.mem_get_info(DEVICE_INDEX)[1])
        tiered = create_tiered_pool(
            backend,
            device_index=DEVICE_INDEX,
            form=PoolForm.TENSOR,
            workload=WorkloadType.GENERATIVE,
            base_allocator=allocator,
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
            compact_policy=compact_policy,
        )
        item = RealCardAssembly(
            tiered=tiered,
            adapter=adapter,
            allocator=allocator,
            gpu=gpu,
            cpu=cpu,
            block_bytes=block_bytes,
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


def _alive(pool, block_id: int) -> bool:
    """该块号是否仍是本池当前活租约（已归还/已交回底座的租约不再可查）。"""
    try:
        pool.block_view(block_id)
    except PoolError:
        return False
    return True


def _reusable_by_tier(pool) -> dict[int, tuple[int, int]]:
    view = pool.query_fragmentation()
    return {t.tier_bytes: (t.reusable_blocks, t.reusable_bytes) for t in view.tiers}


def _mem_allocated() -> int:
    return int(torch.cuda.memory_allocated(DEVICE_INDEX))


def _alloc_tracking_overhead(nbytes: int) -> int:
    """量出 `memory_allocated` 对单张量的记账开销（实测 torch_npu 每张量多计固定字节）。

    `torch.cuda.memory_allocated` 在 NPU 栈上不是精确的请求字节数：每个张量多记一笔
    固定开销（本栈实测值见证据集探针）。这里用一张同大小临时张量实测该开销，避免把
    实现细节写死在断言里；临时张量释放后确认记账回落原值。
    """
    before = _mem_allocated()
    probe = torch.empty(nbytes, dtype=torch.int8, device=f"cuda:{DEVICE_INDEX}")
    after_alloc = _mem_allocated()
    del probe
    after_del = _mem_allocated()
    assert after_del == before, "临时张量释放后 memory_allocated 未回落原值"
    return (after_alloc - before) - int(nbytes)


# ======================================================================
# 用例
# ======================================================================


def test_带整理策略装配一次成功_不给策略时compactor为None(assemble, measured_tier_spec):
    """证据 1：同一现场两种形态 —— 带策略装配成功且 `.compactor` 非 None；不给策略为 None。"""
    block_bytes = measured_tier_spec.base_bytes
    policy = FragmentationPolicy(keep_reusable_bytes=block_bytes)

    with_policy = assemble(compact_policy=policy)
    tiered = with_policy.tiered
    assert tiered.manager is not None and tiered.manager_error is None
    assert tiered.registration is not None
    assert isinstance(tiered.compactor, FragmentationController)
    assert tiered.compactor is not None
    assert tiered.compactor.policy is policy
    assert tiered.budget is None  # 预算仲裁未启用（未给 budget_policy），两件互不牵连
    assert tiered.pool.query_capability().tier_offload_wired is True
    tiers = tuple(tiered.pool.tier_table.tiers)
    assert tiers[:3] == (block_bytes, 2 * block_bytes, 4 * block_bytes)

    without_policy = assemble(compact_policy=None)
    plain = without_policy.tiered
    assert plain.compactor is None
    assert plain.manager is not None and plain.manager_error is None
    assert plain.registration is not None

    print("device_index:", DEVICE_INDEX)
    print("block_bytes:", block_bytes)
    print("tier table:", tiers)
    print("with policy -> manager_error:", tiered.manager_error)
    print("with policy -> compactor is not None:", tiered.compactor is not None)
    print("with policy -> compactor.policy:", tiered.compactor.policy)
    print("without policy -> compactor:", plain.compactor)
    print("without policy -> manager is not None:", plain.manager is not None)


def test_失败到成功_底座在管字节真实下降_二次扫描幂等(assemble, measured_tier_spec):
    """证据 2 / 3 / 5：真卡上一次「碎片挡住 → 整理 → 同一请求成功」链路。"""
    block_bytes = measured_tier_spec.base_bytes
    cap = 4 * block_bytes
    assembly = assemble(compact_policy=FragmentationPolicy(), cap_bytes=cap)
    tiered = assembly.tiered
    pool = tiered.pool
    controller = tiered.compactor
    allocator = assembly.allocator
    assert controller is not None

    tiers = tuple(pool.tier_table.tiers)
    t_small = tiers[0]  # 基档（2 MiB 实例）
    t_big = tiers[1]    # 上一档（4 MiB 实例）
    assert t_small == block_bytes

    in_use_a = pool.alloc_on_stream(t_small, purpose=Purpose.KV_CACHE)
    recyclable = pool.alloc_on_stream(t_small, purpose=Purpose.KV_CACHE)
    in_use_c = pool.alloc_on_stream(t_small, purpose=Purpose.KV_CACHE)
    assert allocator.used_bytes == 3 * block_bytes
    # 归还并排空 ⇒ 该档出现一块「可复用」块（底座仍管着它：碎片占着底座）
    pool.free_block(recyclable.block_id)
    pool.drain_stream(timeout_s=5.0)
    assert _reusable_by_tier(pool)[t_small] == (1, block_bytes)
    assert allocator.used_bytes == 3 * block_bytes

    try:
        # —— 证据 2 前半：请求上一档，该档无空闲块且底座已到上限 ⇒ CapacityExhausted ——
        prompt = (
            f"底座在管 {allocator.used_bytes} / 上限 {cap}：{t_big} 档没有空闲块、"
            f"底座给不出新块"
        )
        with pytest.raises(CapacityExhausted) as excinfo:
            pool.alloc_on_stream(t_big, purpose=Purpose.KV_CACHE)
        failed = excinfo.value
        assert failed.tier_bytes == t_big
        assert failed.nbytes == t_big
        verdict, reason = controller.should_compact()
        assert verdict is True, reason

        # —— 整理前读数（证据 3 对照）——
        # 先强制回收上一用例遗留的可回收引用：pytest 保留的旧帧/闭包若在本用例期间被
        # GC 释放，会一次性放掉框架张量、把与本次整理无关的显存下降混进下面的读数
        gc.collect()
        used_before = allocator.used_bytes
        overhead = _alloc_tracking_overhead(block_bytes)
        mem_alloc_before = _mem_allocated()
        wm_before = pool.query_watermark()
        audit_before = pool.query_audit()
        device_free_before = wm_before.device_free

        rep = controller.compact()

        # —— 证据 2 / 3：确实交回了那一块可复用块 ——
        assert rep.action == "return_to_base" and rep.improved is True
        assert rep.acted_tiers == (t_small,)
        assert rep.per_tier == {t_small: (1, block_bytes)}
        assert rep.returned_blocks == 1 and rep.returned_bytes == block_bytes
        assert rep.skipped_tiers == ()

        used_after = allocator.used_bytes
        mem_alloc_after = _mem_allocated()
        wm_after = pool.query_watermark()
        # 底座在管字节（底座在册活张量）下降量 == 交回字节
        assert used_before - used_after == rep.returned_bytes
        # 设备显存实测（真闸）：扣掉同轮实测的每张量记账开销后，下降量 == 交回字节
        assert mem_alloc_before - mem_alloc_after == (
            rep.returned_bytes + overhead * rep.returned_blocks
        )
        # 池持有字节下降量 == 交回字节；整理后该池无可复用块
        assert wm_before.pool_total - wm_after.pool_total == rep.returned_bytes
        assert wm_after.pool_reusable == 0
        assert wm_after.pool_in_use == wm_before.pool_in_use
        assert rep.before.watermark.pool_total == wm_before.pool_total
        assert rep.after.watermark.pool_total == wm_after.pool_total
        assert not _alive(pool, recyclable.block_id)  # 已交回底座，旧租约不可查

        # —— 证据 2 后半：整理后同一请求成功、可取回底座对象 ——
        post = pool.alloc_on_stream(t_big, purpose=Purpose.KV_CACHE)
        assert post.tier_bytes == t_big
        assert pool.access_block(post.block_id) is not None
        assert allocator.used_bytes == cap  # 用满测试侧上限

        # —— 证据 5：紧接着再整理一次，按 I-10 如实「无改善」，不报成功 ——
        verdict2, reason2 = controller.should_compact()
        assert verdict2 is False and "没有可复用块" in reason2
        used_before_second = allocator.used_bytes
        rep2 = controller.compact()
        assert rep2.action == "none"
        assert rep2.improved is False
        assert rep2.returned_blocks == 0 and rep2.returned_bytes == 0
        assert rep2.per_tier == {} and rep2.acted_tiers == ()
        assert "无改善" in rep2.note
        # 引擎侧逐字段不变（设备侧读数受同 die 共场容器影响，不拿外部噪声做判据；
        # 设备侧同样本打印留痕）
        assert rep2.after.watermark.pool_total == rep2.before.watermark.pool_total
        assert rep2.after.watermark.pool_in_use == rep2.before.watermark.pool_in_use
        assert rep2.after.watermark.pool_reusable == rep2.before.watermark.pool_reusable == 0
        assert rep2.after.watermark.pool_pending == rep2.before.watermark.pool_pending
        assert rep2.after.tiers == rep2.before.tiers
        assert rep2.after.largest_servable_bytes == rep2.before.largest_servable_bytes
        assert rep2.after.engine_fragmentation == rep2.before.engine_fragmentation
        print("second compact full views equal:", rep2.after == rep2.before,
              "| device_free before/after:", rep2.before.watermark.device_free,
              rep2.after.watermark.device_free)
        assert allocator.used_bytes == used_before_second
        assert rep2.audit_after.live_blocks == rep2.audit_before.live_blocks
        assert rep2.audit_after == rep2.audit_before

        # 实测值留痕（-s 时进日志，供报告与证据归档引用）
        print("device_index:", DEVICE_INDEX)
        print("block_bytes:", block_bytes, "tier table:", tiers)
        print("cap_bytes:", cap, "| failed request:", prompt)
        print("raised:", type(failed).__name__, "tier_bytes=", failed.tier_bytes,
              "nbytes=", failed.nbytes)
        print("should_compact before:", verdict, "|", reason)
        print("compact returned_blocks/bytes:", rep.returned_blocks, rep.returned_bytes)
        print("compact acted_tiers:", rep.acted_tiers, "per_tier:", rep.per_tier)
        print("base used_bytes before/after:", used_before, used_after,
              "delta:", used_before - used_after)
        print("device memory_allocated before/after:", mem_alloc_before, mem_alloc_after,
              "delta:", mem_alloc_before - mem_alloc_after,
              "| per-tensor tracking overhead:", overhead,
              "| returned_bytes + overhead*blocks:",
              rep.returned_bytes + overhead * rep.returned_blocks)
        print("pool_total before/after:", wm_before.pool_total, wm_after.pool_total,
              "pool_reusable after:", wm_after.pool_reusable)
        print("device_free before/after:", device_free_before, wm_after.device_free)
        print("audit before:", audit_before)
        print("audit after:", pool.query_audit())
        print("post request tier_bytes:", post.tier_bytes, "block_id:", post.block_id,
              "access_block is not None:", pool.access_block(post.block_id) is not None)
        print("second compact action/improved/returned:", rep2.action, rep2.improved,
              rep2.returned_blocks, "| note:", rep2.note)
        print("second compact after == before:", rep2.after == rep2.before)
    finally:
        for block_view in (in_use_a, in_use_c):
            if _alive(pool, block_view.block_id):
                pool.free_block(block_view.block_id)
        pool.drain_stream(timeout_s=5.0)


def test_不误伤_在用与待回收块前后一个不少租约仍有效(assemble, measured_tier_spec):
    """证据 4：整理只动可复用块；在用 / 待回收块逐字段不变、block_view 不抛。"""
    block_bytes = measured_tier_spec.base_bytes
    assembly = assemble(compact_policy=FragmentationPolicy())
    tiered = assembly.tiered
    pool = tiered.pool
    controller = tiered.compactor
    allocator = assembly.allocator
    assert controller is not None

    tiers = tuple(pool.tier_table.tiers)
    t_small = tiers[0]
    t_mid = tiers[1]

    in_use = pool.alloc_on_stream(t_small, purpose=Purpose.KV_CACHE)
    weight = pool.alloc_on_stream(t_small, purpose=Purpose.WEIGHT)
    # 同档两块可复用块：先全部分配、再全部归还排空（避免后一块命中前一块的复用）
    r1 = pool.alloc_on_stream(t_small, purpose=Purpose.ACTIVATION)
    r2 = pool.alloc_on_stream(t_small, purpose=Purpose.ACTIVATION)
    pool.free_block(r1.block_id)
    pool.free_block(r2.block_id)
    pool.drain_stream(timeout_s=5.0)
    assert _reusable_by_tier(pool)[t_small] == (2, 2 * block_bytes)
    # 待回收块：另一档分配、归还但不排空（状态 = PENDING_RECYCLE）
    pending = pool.alloc_on_stream(t_mid, purpose=Purpose.ACTIVATION)
    pool.free_block(pending.block_id)
    # 池口径：归还即撤销租约，block_view 只认「在用」租约（ledger.require_live）——
    # 待回收块因此**按设计**查不到 block_view（会抛 OwnershipViolation），
    # 它的「一个不少」改由审计/水位计数观测：pending_depth 与 pool_pending。
    with pytest.raises(OwnershipViolation):
        pool.block_view(pending.block_id)
    # 归属校验口径：租约在「在用」时账本项通过（归还即撤销租约是池的既定语义）
    assert pool.verify_block_ownership(in_use.block_id).ok is True
    assert pool.verify_block_ownership(weight.block_id).ok is True

    views_before = {
        bid: pool.block_view(bid) for bid in (in_use.block_id, weight.block_id)
    }
    audit_before = pool.query_audit()
    wm_before = pool.query_watermark()
    assert audit_before.pending_depth == 1
    assert wm_before.pool_pending == t_mid

    try:
        rep = controller.compact()
        assert rep.action == "return_to_base" and rep.improved is True
        assert rep.acted_tiers == (t_small,)
        assert rep.per_tier == {t_small: (2, 2 * block_bytes)}
        assert rep.returned_blocks == 2 and rep.returned_bytes == 2 * block_bytes

        # —— 不误伤：在用块与待回收块 block_view 不抛 OwnershipViolation、逐字段相等 ——
        for block_id, before in views_before.items():
            try:
                after = pool.block_view(block_id)
            except OwnershipViolation:  # pragma: no cover - 命中即失败
                pytest.fail(f"整理后块 {block_id} 的 block_view 抛了 OwnershipViolation")
            assert after == before
            assert after.block_id == before.block_id
            assert after.state is before.state
        assert pool.block_view(in_use.block_id).state is BlockState.IN_USE
        assert pool.block_view(weight.block_id).state is BlockState.IN_USE
        # 租约仍有效（可取回底座对象、归属校验仍通过）
        assert pool.access_block(in_use.block_id) is not None
        assert pool.access_block(weight.block_id) is not None
        assert pool.verify_block_ownership(in_use.block_id).ok is True
        assert pool.verify_block_ownership(weight.block_id).ok is True
        # 待回收块的状态在整理前后逐字不变（归还即撤销租约 → block_view 抛
        # OwnershipViolation；整理既没有把它交回、也没有把它隔离）
        with pytest.raises(OwnershipViolation):
            pool.block_view(pending.block_id)

        audit_after = pool.query_audit()
        wm_after = pool.query_watermark()
        assert audit_after.pending_depth == audit_before.pending_depth == 1
        assert wm_after.pool_pending == wm_before.pool_pending == t_mid
        assert audit_after.quarantined_blocks == audit_before.quarantined_blocks == 0
        assert audit_after.quarantined_bytes == audit_before.quarantined_bytes == 0
        assert wm_after.pool_in_use == wm_before.pool_in_use == 2 * block_bytes
        assert audit_after.live_blocks == audit_before.live_blocks - 2  # 只少 2 块可复用
        assert rep.audit_before == audit_before and rep.audit_after == audit_after
        assert "engine_fragmentation" in rep.limits
        assert "largest_servable_bytes" in rep.limits

        # 实测值留痕
        print("block_bytes:", block_bytes, "tier table:", tiers)
        print("in_use block:", views_before[in_use.block_id])
        print("weight block:", views_before[weight.block_id])
        print("pending lease id:", pending.block_id)
        print("compact returned:", rep.returned_blocks, rep.returned_bytes, rep.per_tier)
        print("audit before:", audit_before)
        print("audit after:", audit_after)
        print("pending_depth before/after:", audit_before.pending_depth,
              audit_after.pending_depth, "| pool_pending:", wm_before.pool_pending,
              wm_after.pool_pending)
        print("pending block_view after compact raises OwnershipViolation (by design: "
              "require_live only for IN_USE)")
        print("live_blocks before/after:", audit_before.live_blocks,
              audit_after.live_blocks)
        print("block_view equal (in_use/weight): True (no OwnershipViolation)")
    finally:
        for block_view in (in_use, weight):
            if _alive(pool, block_view.block_id):
                pool.free_block(block_view.block_id)
        pool.drain_stream(timeout_s=5.0)


def test_保留水线按整档粒度并如实带降级(assemble, measured_tier_spec):
    """证据 6：`keep_reusable_bytes` 按整档粒度执行，`degradations` 如实带那一条。"""
    block_bytes = measured_tier_spec.base_bytes
    keep = block_bytes
    assembly = assemble(
        compact_policy=FragmentationPolicy(keep_reusable_bytes=keep),
        cap_bytes=8 * block_bytes,
    )
    tiered = assembly.tiered
    pool = tiered.pool
    controller = tiered.compactor
    allocator = assembly.allocator
    assert controller is not None

    tiers = tuple(pool.tier_table.tiers)
    t_small = tiers[0]
    t_big = tiers[2]  # 再上一档（4×基档）
    assert tiers[:3] == (t_small, 2 * block_bytes, t_big)

    # 可复用块：上一档 1 块（t_big 字节）+ 基档 2 块（共 2×基档字节）
    big = pool.alloc_on_stream(t_big, purpose=Purpose.KV_CACHE)
    s1 = pool.alloc_on_stream(t_small, purpose=Purpose.ACTIVATION)
    s2 = pool.alloc_on_stream(t_small, purpose=Purpose.ACTIVATION)
    for v in (big, s1, s2):
        pool.free_block(v.block_id)
    pool.drain_stream(timeout_s=5.0)
    by_tier = _reusable_by_tier(pool)
    assert by_tier[t_big] == (1, t_big)
    assert by_tier[t_small] == (2, 2 * block_bytes)

    try:
        # —— 只读报告（只算不做）——
        report = controller.report()
        assert report.reusable_by_tier[t_big] == (1, t_big)
        assert report.reusable_by_tier[t_small] == (2, 2 * block_bytes)
        assert report.eligible_tiers == (t_big,)
        assert report.skipped_tiers == (t_small,)
        assert report.eligible_blocks == 1
        assert report.eligible_bytes == t_big
        verdict, reason = controller.should_compact()
        assert verdict is True, reason

        used_before = allocator.used_bytes
        rep = controller.compact()

        # —— 按整档执行：大档整档交回；基档那两整块整档保留（虽按水线只需留一块）——
        assert rep.action == "return_to_base" and rep.improved is True
        assert rep.acted_tiers == (t_big,)
        assert rep.skipped_tiers == (t_small,)
        assert rep.per_tier == {t_big: (1, t_big)}
        assert rep.returned_blocks == 1 and rep.returned_bytes == t_big
        assert rep.kept_reusable_bytes == 2 * block_bytes  # 保留 2×基档 ≥ 水线 1×基档
        assert rep.after.watermark.pool_reusable == 2 * block_bytes
        assert _reusable_by_tier(pool)[t_small] == (2, 2 * block_bytes)
        assert _reusable_by_tier(pool)[t_big] == (0, 0)
        assert used_before - allocator.used_bytes == rep.returned_bytes

        # —— degradations 如实带那一条 ——
        keys = {d.key for d in rep.degradations}
        assert "keep_line_per_tier_granularity" in keys
        notice = next(
            d for d in rep.degradations if d.key == "keep_line_per_tier_granularity"
        )
        assert "整档保留" in notice.action
        assert "水线" in notice.cost

        # 实测值留痕
        print("block_bytes:", block_bytes, "keep_reusable_bytes:", keep,
              "tier table:", tiers)
        print("reusable_by_tier:", by_tier)
        print("report eligible/skipped/eligible_bytes:", report.eligible_tiers,
              report.skipped_tiers, report.eligible_bytes)
        print("compact acted/skipped/per_tier:", rep.acted_tiers, rep.skipped_tiers,
              rep.per_tier)
        print("returned_blocks/bytes:", rep.returned_blocks, rep.returned_bytes)
        print("kept_reusable_bytes:", rep.kept_reusable_bytes,
              "| pool_reusable after:", rep.after.watermark.pool_reusable)
        print("base used delta:", used_before - allocator.used_bytes)
        print("degradations:", rep.degradations)
    finally:
        pool.drain_stream(timeout_s=5.0)
