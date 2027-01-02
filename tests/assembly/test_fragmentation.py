"""碎片整理（装配层独立入口）的单测：正常 / 边界 / 异常 / 结构四组，全部主机可跑。

钉的是 T-074 S1 测绘报告「问 9 主机侧」列的 9 条断言与本轮四条裁定：

| # | 断言 | 用例 |
|---|---|---|
| 1 | 不给 `compact_policy` ⇒ `tiered.compactor is None`，既有行为不变 | `TestNormal` 第 1 条 |
| 2 | `report().view == pool.query_fragmentation()` 逐字段相等；`tiers` 与账本每档空闲数一致；`largest_servable_bytes` = 有空闲块的最大档 | `TestNormal` 第 3 条 |
| 3 | 跨档闲置可复现：2MiB 可复用块不给小请求用；按档 `compact(tier_bytes=2MiB)` 才交回 | `TestNormal` 第 4 条 |
| 4 | 失败→成功（判据 A）+ 底座在管字节真实下降（判据 B） | `TestNormal` 第 5 条 |
| 5 | 不误伤（判据 C）：在用 / 待回收 / 隔离 / 三类不可复用块前后逐项不变 | `TestBoundary` 第 1 条 |
| 6 | 按档定向只动该档；非法档 ⇒ `InvalidArgument`；`allow_return_to_base=False` ⇒ 零动作 + `action=="none"` + 原因含无搬移/合并 | `TestNormal` 第 6、7 条 / `TestError` 第 1 条 |
| 7 | 幂等（判据 D）：二次扫描返回 0、`improved is False`、note 含「无改善」 | `TestNormal` 第 8 条 |
| 8 | `should_compact()` 不报成功：空池 / 无跨档闲置 / 低于保留水线 ⇒ 假 + 原因；`engine_fragmentation==0` 不当成「无碎片、已整理好」 | `TestNormal` 第 9 条 / `TestBoundary` 第 2、3 条 |
| 9 | 结构纪律：`fragmentation.py` 无芯片字样、不 import 分层与预算；门禁 rc=0 | `TestStructure` |

另钉两条裁定：整理**不写死进预算仲裁**（`TestBoundary` 第 4 条）；保留水线按整档粒度执行
（`TestBoundary` 第 2 条）。

全部由假后端撑起（池 = `tests/pool/fakes.py` 的 `CompletingBackend` / `FakeBaseAllocator`，
搬运 = `tests/tiering/tier_fakes.py` 的 `FakeTierBackend`），不碰真卡、不 import 框架。
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import (
    BLOCK_BYTES,
    DEFAULT_POLICY,
    LEVEL2_CAP,
    TIER_SPEC,
    make_device_backend,
)
from tier_fakes import FakeTierBackend  # noqa: F401  （夹具路径注入同款）

from flagmemory.assembly import (
    BudgetPolicy,
    CompactionReport,
    FragmentationController,
    FragmentationPolicy,
    FragmentationReport,
    TieredPool,
    create_fragmentation_controller,
    create_tiered_pool,
)
from flagmemory.pool import (
    BlockState,
    CapacityExhausted,
    InvalidArgument,
    PoolError,
    PoolForm,
    Purpose,
    WorkloadType,
    create_pool,
)
from fakes import FakeBaseAllocator

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ASSEMBLY_DIR = REPO_ROOT / "flagmemory" / "assembly"

#: 禁用词表：照抄 `tests/assembly/test_budget.py`。
BANNED_CHIP_WORDS = (
    "910",
    "ascend",
    "Ascend",
    "kunlun",
    "Kunlun",
    "mlu",
    "MLU590",
    "ppu",
)


def _tiered(
    device_backend,
    tier_backend,
    *,
    compact_policy: FragmentationPolicy | None = None,
    budget_policy: BudgetPolicy | None = None,
) -> TieredPool:
    kwargs = dict(
        form=PoolForm.HANDLE,
        workload=WorkloadType.GENERATIVE,
        tier_spec=TIER_SPEC,
        level2_capacity_bytes=LEVEL2_CAP,
        policy=DEFAULT_POLICY,
        tier_backend=tier_backend,
    )
    if compact_policy is not None:
        kwargs["compact_policy"] = compact_policy
    if budget_policy is not None:
        kwargs["budget_policy"] = budget_policy
    return create_tiered_pool(device_backend, **kwargs)


def _make_reusable(pool, nbytes: int, *, purpose: Purpose = Purpose.KV_CACHE):
    """分配一块、归还并排空 ⇒ 该档出现一块可复用块（同档不要连续两次调用，会命中复用）。"""
    view = pool.alloc_on_stream(nbytes, purpose=purpose)
    pool.free_block(view.block_id)
    pool.drain_stream()
    return view


def _make_reusable_batch(pool, nbytes: int, count: int, *, purpose: Purpose = Purpose.KV_CACHE):
    """同档造 count 块可复用块：先全部分配、再全部归还排空（避免后一块命中前一块的复用）。"""
    views = [pool.alloc_on_stream(nbytes, purpose=purpose) for _ in range(count)]
    for view in views:
        pool.free_block(view.block_id)
    pool.drain_stream()
    return views


def _tensor_pool(capacity_bytes: int, *, backend=None):
    """张量级形态的池 + 有容量上限的假底座（可判底座在管字节与耗尽）。"""
    allocator = FakeBaseAllocator(capacity_bytes=capacity_bytes)
    device = backend if backend is not None else make_device_backend()
    pool = create_pool(
        device,
        form=PoolForm.TENSOR,
        workload=WorkloadType.GENERATIVE,
        base_allocator=allocator,
        tier_spec=TIER_SPEC,
    )
    return pool, allocator


# ======================================================================
# 正常
# ======================================================================


class TestNormal:
    def test_不给整理策略时句柄compactor为None且既有行为不变(self, device_backend, tier_backend):
        """断言 1：不给 compact_policy ⇒ .compactor is None（整理未启用，如实可查），池照旧可用。"""
        tiered = _tiered(device_backend, tier_backend)
        assert tiered.compactor is None
        assert tiered.budget is None
        view = tiered.pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
        tiered.pool.free_block(view.block_id)
        tiered.pool.drain_stream()
        result = tiered.pool.reclaim(target_bytes=BLOCK_BYTES)
        assert result.released_blocks == 1

    def test_给了整理策略句柄装配compactor且独立入口也能建(self, device_backend, tier_backend):
        policy = FragmentationPolicy()
        tiered = _tiered(device_backend, tier_backend, compact_policy=policy)
        assert isinstance(tiered.compactor, FragmentationController)
        assert tiered.compactor.policy is policy
        # 独立入口：只建池也能建控制器（不依赖分层存储）
        pool = create_pool(
            make_device_backend(),
            form=PoolForm.HANDLE,
            workload=WorkloadType.GENERATIVE,
            tier_spec=TIER_SPEC,
        )
        controller = create_fragmentation_controller(pool, policy=policy)
        assert isinstance(controller, FragmentationController)
        assert controller.policy is policy

    def test_report取数与池碎片视图逐字段相等(self, device_backend, tier_backend):
        """断言 2：report().view == query_fragmentation()；每档空闲数、最大可立刻满足块一致。"""
        tiered = _tiered(device_backend, tier_backend, compact_policy=FragmentationPolicy())
        pool = tiered.pool
        _make_reusable(pool, 2 << 20)
        _make_reusable(pool, BLOCK_BYTES, purpose=Purpose.ACTIVATION)
        view = pool.query_fragmentation()
        rep = tiered.compactor.report()
        assert isinstance(rep, FragmentationReport)
        assert rep.view == view
        assert rep.view.tiers == view.tiers
        assert rep.target_tiers == tuple(pool.tier_table.tiers)
        by_tier = {t.tier_bytes: (t.reusable_blocks, t.reusable_bytes) for t in view.tiers}
        assert rep.reusable_by_tier == by_tier
        assert sum(b for _, b in rep.reusable_by_tier.values()) == view.watermark.pool_reusable
        assert sum(n for n, _ in rep.reusable_by_tier.values()) == 2
        assert view.largest_servable_bytes == max(
            t.tier_bytes for t in view.tiers if t.reusable_blocks
        )
        assert view.largest_servable_bytes == 2 << 20
        assert rep.eligible_tiers == (BLOCK_BYTES, 2 << 20)
        assert rep.eligible_blocks == 2
        assert rep.eligible_bytes == BLOCK_BYTES + (2 << 20)
        assert "不含相邻空闲块合并" in rep.limits
        assert "engine_fragmentation" in rep.limits and "largest_servable_bytes" in rep.limits

    def test_跨档闲置可复现_2MiB块不给小请求用_按档整理才交回(self, device_backend, tier_backend):
        """断言 3：可复用的 2MiB 块不会被 512KiB 请求切用；按档整理才交回底座。"""
        tiered = _tiered(device_backend, tier_backend, compact_policy=FragmentationPolicy())
        pool = tiered.pool
        _make_reusable(pool, 2 << 20)
        audit0 = pool.query_audit()
        small = pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
        assert small.tier_bytes == BLOCK_BYTES
        audit1 = pool.query_audit()
        assert audit1.base_fetches == audit0.base_fetches + 1   # 向底座新取，没用那块 2MiB
        assert audit1.reuse_hits == audit0.reuse_hits
        used_before = device_backend.used_bytes
        rep = tiered.compactor.compact(tier_bytes=2 << 20)
        assert isinstance(rep, CompactionReport)
        assert rep.action == "return_to_base"
        assert rep.acted_tiers == (2 << 20,)
        assert rep.per_tier == {2 << 20: (1, 2 << 20)}
        assert rep.returned_blocks == 1 and rep.returned_bytes == 2 << 20
        assert rep.improved is True
        assert device_backend.used_bytes == used_before - (2 << 20)
        assert rep.after.watermark.pool_reusable == 0

    def test_失败到成功_底座在管字节真实下降(self):
        """断言 4：判据 A（同请求 CapacityExhausted → 整理后成功）+ 判据 B（底座在管字节降 == returned_bytes）。"""
        pool, allocator = _tensor_pool(capacity_bytes=4 << 20)
        controller = create_fragmentation_controller(pool, policy=FragmentationPolicy())
        pool.alloc_on_stream(1 << 20, purpose=Purpose.KV_CACHE)            # 在用 1MiB
        stored = pool.alloc_on_stream(1 << 20, purpose=Purpose.KV_CACHE)    # 之后归还 → 可复用
        pool.alloc_on_stream(1 << 20, purpose=Purpose.KV_CACHE)            # 在用 1MiB
        pool.free_block(stored.block_id)
        pool.drain_stream()                                                 # 三块已在底座上，退回可复用
        assert allocator.used_bytes == 3 << 20
        with pytest.raises(CapacityExhausted) as exc:
            pool.alloc_on_stream(2 << 20, purpose=Purpose.KV_CACHE)
        assert exc.value.tier_bytes == 2 << 20
        verdict, reason = controller.should_compact()
        assert verdict is True, reason
        used_before = allocator.used_bytes
        rep = controller.compact()
        assert rep.returned_blocks == 1 and rep.returned_bytes == 1 << 20
        assert used_before - allocator.used_bytes == rep.returned_bytes      # 判据 B
        assert rep.improved is True
        post = pool.alloc_on_stream(2 << 20, purpose=Purpose.KV_CACHE)       # 判据 A
        assert post.tier_bytes == 2 << 20
        assert pool.access_block(post.block_id) is not None
        assert "engine_fragmentation" in rep.limits and "largest_servable_bytes" in rep.limits
        assert "不看 engine_fragmentation" in rep.basis

    def test_按档定向只动该档(self, device_backend, tier_backend):
        """断言 6 前半：compact(tier_bytes=某档) 只动该档，其它档可复用块原封不动。"""
        tiered = _tiered(device_backend, tier_backend, compact_policy=FragmentationPolicy())
        pool = tiered.pool
        _make_reusable(pool, 2 << 20)
        _make_reusable(pool, BLOCK_BYTES)
        rep = tiered.compactor.compact(tier_bytes=2 << 20)
        assert rep.acted_tiers == (2 << 20,)
        assert rep.returned_blocks == 1 and rep.returned_bytes == 2 << 20
        after = pool.query_fragmentation()
        by_tier = {t.tier_bytes: t.reusable_blocks for t in after.tiers}
        assert by_tier[2 << 20] == 0 and by_tier[BLOCK_BYTES] == 1
        assert rep.kept_reusable_bytes == 0          # 目标档（2MiB 档）整理后没有可复用块
        assert pool.query_watermark().pool_reusable == BLOCK_BYTES  # 512KiB 档那块仍在

    def test_不允许交回底座时零动作且原因写明无搬移无合并(self, device_backend, tier_backend):
        """断言 6 后半：allow_return_to_base=False ⇒ 零动作、action=="none"、原因含无搬移/合并。"""
        tiered = _tiered(device_backend, tier_backend, compact_policy=FragmentationPolicy())
        pool = tiered.pool
        _make_reusable(pool, BLOCK_BYTES)
        used_before = device_backend.used_bytes
        rep = tiered.compactor.compact(allow_return_to_base=False)
        assert rep.action == "none"
        assert rep.improved is False
        assert rep.returned_blocks == 0 and rep.returned_bytes == 0
        assert "无搬移" in rep.note and "合并" in rep.note and "无改善" in rep.note
        assert device_backend.used_bytes == used_before
        assert pool.query_fragmentation().watermark.pool_reusable == BLOCK_BYTES

    def test_二次扫描幂等如实无改善(self, device_backend, tier_backend):
        """断言 7：连扫两次，第二次数 0、improved 假、note 含无改善。"""
        tiered = _tiered(device_backend, tier_backend, compact_policy=FragmentationPolicy())
        pool = tiered.pool
        _make_reusable(pool, BLOCK_BYTES)
        first = tiered.compactor.compact()
        assert first.improved is True and first.returned_blocks == 1
        used_after_first = device_backend.used_bytes
        second = tiered.compactor.compact()
        assert second.action == "none"
        assert second.improved is False
        assert second.returned_blocks == 0 and second.returned_bytes == 0
        assert "无改善" in second.note
        assert device_backend.used_bytes == used_after_first
        assert second.after == second.before

    def test_should_compact只判不做且不报成功(self, device_backend, tier_backend):
        """断言 8：空池 / 无跨档闲置 ⇒ 假 + 原因；只判不做；engine_fragmentation==0 不当成功。"""
        tiered = _tiered(device_backend, tier_backend, compact_policy=FragmentationPolicy())
        pool = tiered.pool
        verdict, reason = tiered.compactor.should_compact()
        assert verdict is False
        assert "池为空" in reason and "I-10" in reason
        assert "engine_fragmentation==0" in reason
        assert pool.query_fragmentation().engine_fragmentation == 0.0
        # 无跨档闲置（全在用，没有可复用块）
        in_use = pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
        verdict, reason = tiered.compactor.should_compact()
        assert verdict is False
        assert "没有可复用块" in reason
        # 有可复用块 ⇒ 值得整理，且只判不做（池状态不变）
        pool.free_block(in_use.block_id)
        pool.drain_stream()
        view_before = pool.query_fragmentation()
        audit_before = pool.query_audit()
        verdict, reason = tiered.compactor.should_compact()
        assert verdict is True
        assert "交回底座" in reason and "engine_fragmentation" in reason
        assert pool.query_fragmentation() == view_before
        assert pool.query_audit() == audit_before


# ======================================================================
# 边界
# ======================================================================


class TestBoundary:
    def test_不误伤_在用待回收隔离与三类不可复用块前后不变(self):
        """断言 5：整理只管可复用块；在用 / 待回收 / 隔离 / 权重 / 通信缓冲 / 未声明块逐项不动。"""
        pool, allocator = _tensor_pool(capacity_bytes=16 << 20)
        controller = create_fragmentation_controller(pool, policy=FragmentationPolicy())
        # 隔离块：先造一块可复用块并让底座释放报错 ⇒ 池转隔离并抛错
        allocator.fail_release = True
        doomed = pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.SCRATCH)
        pool.free_block(doomed.block_id)
        pool.drain_stream()
        with pytest.raises(PoolError):
            pool.compact(tier_bytes=BLOCK_BYTES)
        allocator.fail_release = False
        audit_q = pool.query_audit()
        assert audit_q.quarantined_blocks == 1 and audit_q.quarantined_bytes == BLOCK_BYTES
        # 在用的 KV 块 + 三类不可复用用途块（都不动）
        in_use = pool.alloc_on_stream(1 << 20, purpose=Purpose.KV_CACHE)
        protected = [
            pool.alloc_on_stream(BLOCK_BYTES, purpose=p)
            for p in (Purpose.WEIGHT, Purpose.COMM_BUFFER, Purpose.UNDECLARED)
        ]
        protected_views = {v.block_id: pool.block_view(v.block_id) for v in protected}
        in_use_view = pool.block_view(in_use.block_id)
        # 两块同档可复用块（整理会交回这两块）
        _make_reusable_batch(pool, BLOCK_BYTES, 2, purpose=Purpose.ACTIVATION)
        # 待回收块：归还但不排空
        pending = pool.alloc_on_stream(1 << 20, purpose=Purpose.ACTIVATION)
        pool.free_block(pending.block_id)
        audit_before = pool.query_audit()
        wm_before = pool.query_watermark()
        rep = controller.compact()
        assert rep.returned_blocks == 2 and rep.returned_bytes == 2 * BLOCK_BYTES
        assert rep.per_tier == {BLOCK_BYTES: (2, 2 * BLOCK_BYTES)}
        # 在用块：状态 / 租约号 / 字节逐项不变
        assert pool.block_view(in_use.block_id) == in_use_view
        assert pool.block_view(in_use.block_id).state is BlockState.IN_USE
        for block_id, before in protected_views.items():
            assert pool.block_view(block_id) == before
        by_purpose = {v.purpose for v in protected_views.values()}
        assert by_purpose == {Purpose.WEIGHT, Purpose.COMM_BUFFER, Purpose.UNDECLARED}
        # 待回收 / 隔离：计数与字节不变
        audit_after = pool.query_audit()
        wm_after = pool.query_watermark()
        assert audit_after.pending_depth == audit_before.pending_depth == 1
        assert wm_after.pool_pending == wm_before.pool_pending == (1 << 20)
        assert audit_after.quarantined_blocks == audit_before.quarantined_blocks == 1
        assert audit_after.quarantined_bytes == audit_before.quarantined_bytes == BLOCK_BYTES
        assert audit_after.quarantine_reasons == audit_before.quarantine_reasons
        # 只有可复用块被交回：在世块数只少 2，报告里的前后审计原文与池一致
        assert audit_after.live_blocks == audit_before.live_blocks - 2
        assert rep.audit_before == audit_before and rep.audit_after == audit_after
        assert "engine_fragmentation" in rep.limits

    def test_保留水线按整档粒度保留(self, device_backend, tier_backend):
        """保留水线：keep_reusable_bytes 至少保留多少可复用字节（池只能整档交回 ⇒ 整档留下）。"""
        policy = FragmentationPolicy(keep_reusable_bytes=BLOCK_BYTES)
        tiered = _tiered(device_backend, tier_backend, compact_policy=policy)
        pool = tiered.pool
        _make_reusable(pool, 2 << 20)
        _make_reusable_batch(pool, BLOCK_BYTES, 2, purpose=Purpose.ACTIVATION)
        rep = tiered.compactor.compact()
        # 2MiB 档整档交回（剩 2×512KiB=1MiB ≥ 水线 512KiB）；512KiB 档整档保留（再交就跌破水线）
        assert rep.acted_tiers == (2 << 20,)
        assert rep.skipped_tiers == (BLOCK_BYTES,)
        assert rep.returned_bytes == 2 << 20 and rep.returned_blocks == 1
        assert rep.kept_reusable_bytes == 2 * BLOCK_BYTES
        assert "keep_line_per_tier_granularity" in {d.key for d in rep.degradations}
        # 水线把可交回档位全拦住 ⇒ should_compact 假、compact 零动作、如实无改善
        controller = create_fragmentation_controller(
            pool, policy=FragmentationPolicy(keep_reusable_bytes=2 * BLOCK_BYTES)
        )
        verdict, reason = controller.should_compact()
        assert verdict is False
        assert "保留水线" in reason
        rep2 = controller.compact()
        assert rep2.action == "none" and rep2.improved is False and rep2.returned_blocks == 0
        assert "无改善" in rep2.note
        assert pool.query_fragmentation().watermark.pool_reusable == 2 * BLOCK_BYTES

    def test_最小池门槛与水位参考(self, device_backend, tier_backend):
        """min_pool_bytes 门槛与 trigger_min_engine_ratio 水位参考（仅参考、不是碎片率）。"""
        pooled = _tiered(
            device_backend,
            tier_backend,
            compact_policy=FragmentationPolicy(min_pool_bytes=4 << 20),
        )
        pool = pooled.pool
        _make_reusable(pool, BLOCK_BYTES)
        used_before = device_backend.used_bytes
        verdict, reason = pooled.compactor.should_compact()
        assert verdict is False and "min_pool_bytes" in reason
        rep = pooled.compactor.compact()
        assert rep.action == "none" and rep.improved is False and "无改善" in rep.note
        assert "min_pool_bytes" in rep.note
        assert device_backend.used_bytes == used_before

    def test_水位参考只作下限不参与有效性判定(self, device_backend, tier_backend):
        tiered = _tiered(
            device_backend,
            tier_backend,
            compact_policy=FragmentationPolicy(trigger_min_engine_ratio=0.9),
        )
        pool = tiered.pool
        pool.alloc_on_stream(2 << 20, purpose=Purpose.KV_CACHE)     # 在用 2MiB
        _make_reusable(pool, BLOCK_BYTES)                           # 可复用 512KiB
        view = pool.query_fragmentation()
        assert view.engine_fragmentation == pytest.approx(BLOCK_BYTES / (BLOCK_BYTES + (2 << 20)))
        verdict, reason = tiered.compactor.should_compact()
        assert verdict is False and "水位参考" in reason
        # 把下限调低到当前读数以下 ⇒ 允许整理
        lower = create_fragmentation_controller(
            pool, policy=FragmentationPolicy(trigger_min_engine_ratio=0.1)
        )
        verdict, reason = lower.should_compact()
        assert verdict is True and "交回底座" in reason

    def test_预算仲裁不写死整理_默认不触碰compactor(self, device_backend, tier_backend):
        """裁定二：整理以独立入口为主，budget.arbitrate() 不调用池的 compact。"""
        budget_policy = BudgetPolicy(
            total_bytes=8 * BLOCK_BYTES,
            per_purpose={Purpose.ACTIVATION: 0},
        )
        tiered = _tiered(
            device_backend,
            tier_backend,
            compact_policy=FragmentationPolicy(),
            budget_policy=budget_policy,
        )
        pool = tiered.pool
        assert tiered.budget is not None and tiered.compactor is not None
        pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.ACTIVATION)   # 在用，超封顶 0
        kv = pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
        pool.free_block(kv.block_id)
        pool.drain_stream()                                             # KV 块进可复用
        calls: list[dict] = []
        real_compact = pool.compact

        def spy_compact(*args, **kwargs):
            calls.append(dict(kwargs))
            return real_compact(*args, **kwargs)

        pool.compact = spy_compact  # type: ignore[method-assign]
        out = tiered.budget.arbitrate(allow_tier_offload=False)
        assert calls == [], "预算仲裁不得调用池的 compact（整理不写死进仲裁）"
        assert out.reclaim is not None and out.reclaim.released_blocks == 1
        assert out.resolved is False, "在用的 ACTIVATION 超封顶回收动不了，如实记未解决"


# ======================================================================
# 异常
# ======================================================================


class TestError:
    def test_整理不在档位表里的档沿用池的报错(self, device_backend, tier_backend):
        tiered = _tiered(device_backend, tier_backend, compact_policy=FragmentationPolicy())
        with pytest.raises(InvalidArgument, match="不在档位表"):
            tiered.compactor.compact(tier_bytes=12345)

    def test_参数类型守卫(self, device_backend, tier_backend):
        tiered = _tiered(device_backend, tier_backend, compact_policy=FragmentationPolicy())
        with pytest.raises(InvalidArgument):
            tiered.compactor.compact(tier_bytes=True)  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument):
            tiered.compactor.compact(tier_bytes="512")  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument):
            tiered.compactor.compact(allow_return_to_base="yes")  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument, match="compact_policy"):
            _tiered(device_backend, tier_backend, compact_policy="not-a-policy")  # type: ignore[arg-type]

    def test_整理策略校验与构造守卫(self, device_backend):
        with pytest.raises(InvalidArgument, match="target_tiers"):
            FragmentationPolicy(target_tiers=123)  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument, match="target_tiers"):
            FragmentationPolicy(target_tiers=(0,))  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument, match="target_tiers"):
            FragmentationPolicy(target_tiers=(True,))  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument, match="allow_return_to_base"):
            FragmentationPolicy(allow_return_to_base="yes")  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument, match="keep_reusable_bytes"):
            FragmentationPolicy(keep_reusable_bytes=-1)
        with pytest.raises(InvalidArgument, match="min_pool_bytes"):
            FragmentationPolicy(min_pool_bytes=1.5)  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument, match="trigger_min_engine_ratio"):
            FragmentationPolicy(trigger_min_engine_ratio=1.5)
        with pytest.raises(InvalidArgument, match="trigger_min_engine_ratio"):
            FragmentationPolicy(trigger_min_engine_ratio=True)  # type: ignore[arg-type]
        pool = create_pool(
            make_device_backend(),
            form=PoolForm.HANDLE,
            workload=WorkloadType.GENERATIVE,
            tier_spec=TIER_SPEC,
        )
        with pytest.raises(InvalidArgument, match="池实例"):
            create_fragmentation_controller("not-a-pool", policy=FragmentationPolicy())  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument, match="FragmentationPolicy"):
            create_fragmentation_controller(pool, policy="nope")  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument, match="不在池的档位表里"):
            create_fragmentation_controller(
                pool, policy=FragmentationPolicy(target_tiers=(12345,))
            )

    def test_target_tiers限定范围时只整理这些档(self, device_backend, tier_backend):
        policy = FragmentationPolicy(target_tiers=(BLOCK_BYTES,))
        tiered = _tiered(device_backend, tier_backend, compact_policy=policy)
        pool = tiered.pool
        _make_reusable(pool, 2 << 20)
        _make_reusable(pool, BLOCK_BYTES)
        assert tiered.compactor.report().target_tiers == (BLOCK_BYTES,)
        rep = tiered.compactor.compact()
        assert rep.target_tiers == (BLOCK_BYTES,)
        assert rep.acted_tiers == (BLOCK_BYTES,)
        assert rep.returned_bytes == BLOCK_BYTES
        after = {t.tier_bytes: t.reusable_blocks for t in pool.query_fragmentation().tiers}
        assert after[2 << 20] == 1 and after[BLOCK_BYTES] == 0


# ======================================================================
# 结构纪律（断言 9）
# ======================================================================


class TestStructure:
    def test_碎片整理模块源码不出现芯片字样(self):
        offenders: list[str] = []
        for path in sorted(ASSEMBLY_DIR.glob("*.py")):
            if path.name == "registry.py":
                continue
            source = path.read_text(encoding="utf-8")
            for word in BANNED_CHIP_WORDS:
                if word in source:
                    offenders.append(f"{path.name} 出现 {word!r}")
        assert offenders == [], f"装配层出现芯片字样：{offenders}"

    def test_碎片整理模块不import分层存储与预算仲裁(self):
        """整理模块只经池的对外口；不 import 分层、不 import 预算仲裁（不互相 import）。"""
        tree = ast.parse((ASSEMBLY_DIR / "fragmentation.py").read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
            elif isinstance(node, ast.ImportFrom) and node.level:
                imported.append("." * node.level + (node.module or ""))
        assert not [n for n in imported if "tiering" in n], imported
        assert not [n for n in imported if "budget" in n], imported
        assert not [n for n in imported if n.endswith(".tiered_pool")], imported

    def test_分层门禁本仓零违规(self):
        result = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "check_layering.py"), str(REPO_ROOT)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "门禁通过" in result.stdout
