"""预算仲裁（按用途标签）的单测：正常 / 边界 / 异常 / 结构四组，全部主机可跑。

钉的是 T-072 S1 测绘报告「问 8 主机侧」列的 10 条断言 + 本轮补的让量限幅与负载类型口径：

| # | 断言 | 用例 |
|---|---|---|
| 1 | 不给 `budget_policy` ⇒ `tiered.budget is None`，既有行为不变 | `TestNormal` 第 1 条 |
| 2 | `report()` 各标签在用 == `query_budget().allocated_by_purpose`；池持有 == 水位；三区边界压线判读 | `TestNormal` 第 2、3 条 |
| 3 | 超支时 `arbitrate()` 只调一次 `pool.reclaim`，`requested == target == 算出的超支量`，回报与池返回逐字段相等 | `TestNormal` 第 4、5 条 |
| 4 | 未超支：调池 0 次、`reclaim is None`、`met_target is None`，不报成功 | `TestNormal` 第 6 条 |
| 5 | 不可回收标签超封顶：一块不动、`unaddressable_over_bytes` 如实、不谎报 `met_target=True` | `TestNormal` 第 7 条 |
| 6 | 只动 `可复用`：在用 / 待回收不变；目标量大于可复用量 ⇒ `met_target=False` 且如实写未解决 | `TestBoundary` 第 1、2 条 |
| 7 | `admit()`：封顶内允许；将超封顶拒绝并附建议让位量；标签 / 字节数非法报错 | `TestNormal` 第 8 条 / `TestError` 第 1 条 |
| 8 | 退一级（`manager=None`）：显式 `True` 抛 `NotWired`；`None` 的降级口径写进 basis | `TestError` 第 2、3 条 |
| 9 | 结构纪律：`budget.py` 无芯片字样、不 import 分层、分层门禁零违规 | `TestStructure` |
| 10 | `I-7`：`compressible_reading` 与池视图同值（生成式 / 向量化各取一次） | `TestNormal` 第 9 条 |

全部由假后端撑起（池 = `tests/pool/fakes.py` 的 `CompletingBackend`，搬运 =
`tests/tiering/tier_fakes.py` 的 `FakeTierBackend`），不碰真卡、不 import 框架。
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
    DEVICE_TOTAL,
    LEVEL2_CAP,
    N_BLOCKS,
    TIER_SPEC,
    alloc_kv_blocks,
    make_device_backend,
)
from tier_fakes import FakeTierBackend

from flagmemory.assembly import (
    AdmissionVerdict,
    BudgetArbiter,
    BudgetPolicy,
    BudgetReport,
    BudgetZone,
    TieredPool,
    create_budget_arbiter,
    create_tiered_pool,
)
from flagmemory.pool import (
    BlockState,
    InvalidArgument,
    NotWired,
    PoolForm,
    Purpose,
    WorkloadType,
    create_pool,
)
from flagmemory.tiering.manager import TierConfigError

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ASSEMBLY_DIR = REPO_ROOT / "flagmemory" / "assembly"

#: 禁用词表：照抄 `tests/tiering/test_manager.py::TestLayering` 与 `test_tiered_pool.py`。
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


def _policy(*, total_blocks: int, caps=None, limit_at=0.85, reclaim_at=0.95) -> BudgetPolicy:
    """按块数写预算策略（几何 = conftest：一块 512 KiB，设备 8 块）。"""
    return BudgetPolicy(
        total_bytes=total_blocks * BLOCK_BYTES,
        per_purpose={p: n * BLOCK_BYTES for p, n in (caps or {}).items()},
        limit_at=limit_at,
        reclaim_at=reclaim_at,
    )


def _tiered(
    device_backend,
    tier_backend,
    *,
    policy: BudgetPolicy | None = None,
    workload: WorkloadType | None = WorkloadType.GENERATIVE,
    level2_capacity_bytes: int = LEVEL2_CAP,
) -> TieredPool:
    kwargs = dict(
        form=PoolForm.HANDLE,
        workload=workload,
        tier_spec=TIER_SPEC,
        level2_capacity_bytes=level2_capacity_bytes,
        policy=DEFAULT_POLICY,
        tier_backend=tier_backend,
    )
    if policy is not None:
        kwargs["budget_policy"] = policy
    return create_tiered_pool(device_backend, **kwargs)


def _track_all(tiered: TieredPool, blocks) -> None:
    for view in blocks:
        tiered.candidates.track(view.block_id)


def _count_reclaim(monkeypatch, pool) -> tuple[list[dict], list]:
    """给 `pool.reclaim` 挂一个只计数、不改行为的观察器（返回 kwargs 列表与结果列表）。"""
    calls: list[dict] = []
    results: list = []
    real = pool.reclaim

    def spy(*args, **kwargs):
        calls.append(dict(kwargs))
        outcome = real(*args, **kwargs)
        results.append(outcome)
        return outcome

    monkeypatch.setattr(pool, "reclaim", spy)
    return calls, results


# ======================================================================
# 正常
# ======================================================================


class TestNormal:
    def test_不给预算策略时句柄budget为None且既有行为不变(self, device_backend, tier_backend):
        """断言 1：不给 budget_policy ⇒ .budget is None（仲裁未启用，如实可查），池照旧可回收。"""
        tiered = _tiered(device_backend, tier_backend)
        assert tiered.budget is None
        blocks = alloc_kv_blocks(tiered.pool, tier_backend, N_BLOCKS)
        _track_all(tiered, blocks)
        result = tiered.pool.reclaim(target_bytes=N_BLOCKS * BLOCK_BYTES, allow_tier_offload=True)
        assert result.met_target is True
        assert result.tier_offloaded_bytes == N_BLOCKS * BLOCK_BYTES

    def test_报告取数与池预算视图逐项相等(self, device_backend, tier_backend):
        """断言 2：各标签在用 == query_budget().allocated_by_purpose；池持有 == 水位。"""
        tiered = _tiered(device_backend, tier_backend, policy=_policy(total_blocks=8))
        alloc_kv_blocks(tiered.pool, tier_backend, 2)
        tiered.pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.ACTIVATION)
        assert tiered.budget is not None
        rep = tiered.budget.report()
        view = tiered.pool.query_budget()
        assert isinstance(rep, BudgetReport)
        assert rep.in_use_by_purpose == view.allocated_by_purpose
        assert rep.in_use_by_purpose[Purpose.KV_CACHE] == 2 * BLOCK_BYTES
        assert rep.pool_total_bytes == view.watermark.pool_total == 3 * BLOCK_BYTES
        assert rep.total_over_bytes == 0 and rep.over_bytes == 0
        assert rep.source == view.source and rep.source, "取数来源必须标明（池自统计）"
        assert "per_purpose_reusable_unavailable" in {d.key for d in rep.degradations}
        assert set(rep.reusable_by_purpose) == set(Purpose)
        assert all(v is None for v in rep.reusable_by_purpose.values())
        assert rep.pool_reusable_bytes == view.watermark.pool_reusable
        assert rep.compressible_bytes == view.compressible_bytes

    def test_三区边界压线判读显式(self, device_backend, tier_backend):
        """断言 2 后半：刚好等于 limit_at / reclaim_at 的压线判读不走浮点误差。"""
        # 10 块封顶、边界 0.3 / 0.7（非二进制精确小数）：在用量 3 块 = 刚好 limit_at。
        policy = _policy(total_blocks=10, limit_at=0.3, reclaim_at=0.7)
        tiered = _tiered(device_backend, tier_backend, policy=policy)
        alloc_kv_blocks(tiered.pool, tier_backend, 1)
        assert tiered.budget.report().zone is BudgetZone.OBSERVE  # 0.1
        alloc_kv_blocks(tiered.pool, tier_backend, 2)
        assert tiered.budget.report().zone is BudgetZone.LIMIT  # 3 块 = 刚好 limit_at
        alloc_kv_blocks(tiered.pool, tier_backend, 1)
        assert tiered.budget.report().zone is BudgetZone.LIMIT  # 4 块 = 0.4
        alloc_kv_blocks(tiered.pool, tier_backend, 3)
        assert tiered.budget.report().zone is BudgetZone.RECLAIM  # 7 块 = 刚好 reclaim_at

    def test_超支时只调一次池回收且目标量与回报逐字段对得上(
        self, device_backend, tier_backend, monkeypatch
    ):
        """断言 3：一次 arbitrate 只调一次 pool.reclaim；requested==target==超支量；回报即池返回。"""
        policy = _policy(total_blocks=4, caps={Purpose.KV_CACHE: 2})
        tiered = _tiered(device_backend, tier_backend, policy=policy)
        blocks = alloc_kv_blocks(tiered.pool, tier_backend, 4)
        _track_all(tiered, blocks)
        calls, results = _count_reclaim(monkeypatch, tiered.pool)
        out = tiered.budget.arbitrate(allow_tier_offload=True)
        assert len(calls) == 1, f"应只调一次 pool.reclaim，实际 {len(calls)} 次"
        assert calls[0] == {"target_bytes": 2 * BLOCK_BYTES, "allow_tier_offload": True}
        assert out.requested_bytes == out.target_bytes == out.before.over_bytes == 2 * BLOCK_BYTES
        assert out.reclaim is not None and out.reclaim == results[0]
        assert out.met_target is out.reclaim.met_target is True
        assert out.resolved is True
        assert out.released_by_purpose == out.reclaim.released_by_purpose
        assert out.released_by_purpose.get(Purpose.KV_CACHE) == 2 * BLOCK_BYTES
        assert out.after.over_bytes == 0
        assert out.after.in_use_by_purpose[Purpose.KV_CACHE] == 2 * BLOCK_BYTES
        assert out.tier_offload is True
        assert "tier_offload_unavailable" not in {d.key for d in out.degradations}

    def test_让量限幅_分层换出按目标量停而不是换到顶(self, device_backend, tier_backend):
        """缺口 4（让多少的控制）：目标 2 块时只换出 2 块，候选里其余 2 块不动。"""
        policy = _policy(total_blocks=4, caps={Purpose.KV_CACHE: 2})
        tiered = _tiered(device_backend, tier_backend, policy=policy)
        blocks = alloc_kv_blocks(tiered.pool, tier_backend, 4)
        _track_all(tiered, blocks)
        out = tiered.budget.arbitrate(allow_tier_offload=True)
        assert out.reclaim is not None
        assert out.reclaim.tier_offloaded_bytes == 2 * BLOCK_BYTES
        watermark = tiered.manager.query_tier_watermark()
        assert watermark.level2.entry_count == 2
        assert watermark.level2.used_bytes == 2 * BLOCK_BYTES
        assert out.after.in_use_by_purpose[Purpose.KV_CACHE] == 2 * BLOCK_BYTES, (
            "目标量之外的在用 KV 块不应被换出"
        )
        assert "RECLAIM_ORDER" in out.basis and "target_bytes" in out.basis
        assert "分层换出=True" in out.basis

    def test_未超支时不调池不报成功(self, device_backend, tier_backend, monkeypatch):
        """断言 4：未超支 ⇒ 池回收调用 0 次、reclaim/met_target 为 None、resolved 为 None。"""
        tiered = _tiered(device_backend, tier_backend, policy=_policy(total_blocks=8))
        alloc_kv_blocks(tiered.pool, tier_backend, 1)
        calls, _ = _count_reclaim(monkeypatch, tiered.pool)
        out = tiered.budget.arbitrate()
        assert calls == []
        assert out.requested_bytes == 0
        assert out.reclaim is None and out.met_target is None and out.resolved is None
        assert out.before is out.after
        assert "未超预算" in out.note and "不报成功" in out.note

    def test_不可回收标签超封顶_一块不动_不谎报解决(self, device_backend, tier_backend):
        """断言 5：权重标签超封顶 ⇒ 不动块、unaddressable 如实、met_target 不为真。"""
        policy = _policy(total_blocks=8, caps={Purpose.WEIGHT: 1})
        tiered = _tiered(device_backend, tier_backend, policy=policy)
        weights = [
            tiered.pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.WEIGHT) for _ in range(2)
        ]
        rep = tiered.budget.report()
        assert rep.over_by_purpose == {Purpose.WEIGHT: BLOCK_BYTES}
        assert rep.unaddressable_over_bytes == BLOCK_BYTES
        assert rep.over_bytes == BLOCK_BYTES
        out = tiered.budget.arbitrate(allow_tier_offload=False)
        assert out.reclaim is not None
        assert out.reclaim.released_bytes == 0 and out.reclaim.tier_offloaded_bytes == 0
        assert out.met_target is False, "池一格都没让出来，不许报 met_target=True"
        assert out.resolved is False
        assert out.unaddressable_over_bytes == BLOCK_BYTES
        assert "未完全解决" in out.note and "不可回收" in out.note
        for view in weights:
            assert tiered.pool.block_view(view.block_id).state is BlockState.IN_USE
        assert tiered.pool.query_audit().live_blocks == 2

    def test_分配准入判定(self, device_backend, tier_backend):
        """断言 7：封顶内允许；将超封顶拒绝并附建议让位量。只判不分配。"""
        policy = _policy(total_blocks=4, caps={Purpose.KV_CACHE: 2})
        tiered = _tiered(device_backend, tier_backend, policy=policy)
        alloc_kv_blocks(tiered.pool, tier_backend, 2)
        before = tiered.pool.query_audit().live_blocks
        verdict = tiered.budget.admit(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
        assert isinstance(verdict, AdmissionVerdict)
        assert verdict.admitted is False
        assert verdict.purpose_headroom_bytes == 0
        assert verdict.total_headroom_bytes == 2 * BLOCK_BYTES
        assert verdict.suggested_release_bytes == BLOCK_BYTES
        assert verdict.zone is BudgetZone.OBSERVE
        allowed = tiered.budget.admit(BLOCK_BYTES, purpose=Purpose.ACTIVATION)
        assert allowed.admitted is True and allowed.purpose_headroom_bytes is None
        assert allowed.suggested_release_bytes == 0
        assert tiered.pool.query_audit().live_blocks == before, "admit 只判不分配"
        weight_policy = _policy(total_blocks=4, caps={Purpose.WEIGHT: 1})
        other = _tiered(device_backend, tier_backend, policy=weight_policy)
        other.pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.WEIGHT)
        refused = other.budget.admit(BLOCK_BYTES, purpose=Purpose.WEIGHT)
        assert refused.admitted is False
        assert refused.suggested_release_bytes == 0, "不可回收标签让位不解决，不给假建议"
        assert "永不被回收" in refused.note

    def test_I7可压余量判读与池视图同值(self, device_backend, tier_backend):
        """断言 10：report().compressible_reading 非空且与 query_budget() 同值（两类负载各一次）。"""
        for workload in (WorkloadType.GENERATIVE, WorkloadType.EMBEDDING):
            backend = make_device_backend()
            tbackend = FakeTierBackend()
            tiered = _tiered(
                backend, tbackend, policy=_policy(total_blocks=8), workload=workload
            )
            alloc_kv_blocks(tiered.pool, tbackend, 2)
            view = tiered.pool.query_budget()
            rep = tiered.budget.report()
            assert rep.compressible_reading == view.compressible_reading
            assert rep.compressible_reading.strip()
            assert rep.workload is workload
            assert rep.workload_effective is workload


# ======================================================================
# 边界
# ======================================================================


class TestBoundary:
    def test_只动可复用_在用与待回收前后不变(self, device_backend, tier_backend):
        """断言 6 前半：在用 / 待回收块一块不动；目标量大于可复用总量 ⇒ 未达目标如实。"""
        policy = _policy(total_blocks=2, caps={Purpose.KV_CACHE: 1})
        tiered = _tiered(device_backend, tier_backend, policy=policy)
        blocks = alloc_kv_blocks(tiered.pool, tier_backend, 4)
        tiered.pool.free_block(blocks[0].block_id)  # 进待回收，尚未推进
        audit_before = tiered.pool.query_audit()
        assert audit_before.pending_depth == 1
        rep_before = tiered.budget.report()
        assert rep_before.over_bytes == 2 * BLOCK_BYTES
        out = tiered.budget.arbitrate(allow_tier_offload=False)
        assert out.reclaim is not None
        assert out.reclaim.released_bytes == 0, "待回收 / 在用块都不是可复用，不该被交回"
        assert out.met_target is False, "目标量大于可复用总量，必须如实标未达目标"
        assert out.resolved is False
        audit_after = tiered.pool.query_audit()
        assert audit_after.pending_depth == 1
        assert audit_after.live_blocks == audit_before.live_blocks == 4
        for view in blocks[1:]:
            assert tiered.pool.block_view(view.block_id).state is BlockState.IN_USE
        assert "未完全解决" in out.note

    def test_可复用量不足目标量时部分释放并如实写未解决(self, device_backend, tier_backend):
        """断言 6 后半：只有 1 块可复用、目标 2 块 ⇒ 交回 1 块、met_target=False、超支仍在。"""
        policy = _policy(total_blocks=2, caps={Purpose.KV_CACHE: 0})
        tiered = _tiered(device_backend, tier_backend, policy=policy)
        blocks = alloc_kv_blocks(tiered.pool, tier_backend, 3)
        tiered.pool.free_block(blocks[0].block_id)
        tiered.pool.drain_stream(timeout_s=0.0)  # 推进到可复用
        rep = tiered.budget.report()
        assert rep.pool_reusable_bytes == BLOCK_BYTES
        assert rep.over_bytes == 2 * BLOCK_BYTES
        out = tiered.budget.arbitrate(allow_tier_offload=False)
        assert out.reclaim is not None
        assert out.reclaim.released_bytes == BLOCK_BYTES
        assert out.reclaim.met_target is False
        assert out.resolved is False
        assert out.after.pool_total_bytes == 2 * BLOCK_BYTES
        assert out.after.over_bytes == 2 * BLOCK_BYTES
        assert out.after.in_use_by_purpose[Purpose.KV_CACHE] == 2 * BLOCK_BYTES

    def test_混合负载按生成式最保守处理_不压并发容量(self, device_backend, tier_backend):
        """负载类型未明确给出（混合）：判读按生成式保守，可复用量不当可压余量。"""
        tiered = _tiered(
            device_backend,
            tier_backend,
            policy=_policy(total_blocks=2),
            workload=WorkloadType.MIXED,
        )
        blocks = alloc_kv_blocks(tiered.pool, tier_backend, 2)
        tiered.pool.free_block(blocks[0].block_id)
        tiered.pool.drain_stream(timeout_s=0.0)
        rep = tiered.budget.report()
        assert rep.workload_effective is WorkloadType.GENERATIVE
        assert rep.compressible_applied_bytes == 0
        assert rep.effective_held_bytes == rep.pool_total_bytes == 2 * BLOCK_BYTES
        assert rep.pool_reusable_bytes == BLOCK_BYTES
        assert "workload_unspecified_conservative" in {d.key for d in rep.degradations}
        assert "生成式" in rep.workload_basis
        # 生成式口径下可复用量不算余量 ⇒ 再要一块装不下
        verdict = tiered.budget.admit(BLOCK_BYTES, purpose=Purpose.ACTIVATION)
        assert verdict.admitted is False

    def test_向量化负载把可压余量计入准入剩余(self, device_backend, tier_backend):
        """判据 3：向量化负载的池是纯余量（可压）；同样是 2 块持有，准入口径与生成式不同。"""
        policy = _policy(total_blocks=2)
        gen = _tiered(
            device_backend, tier_backend, policy=policy, workload=WorkloadType.GENERATIVE
        )
        emb = _tiered(
            make_device_backend(),
            FakeTierBackend(),
            policy=policy,
            workload=WorkloadType.EMBEDDING,
        )
        # 各自铺 2 块 KV 并全部归还到可复用（持有仍在池里）
        for tiered in (gen, emb):
            blocks = [
                tiered.pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
                for _ in range(2)
            ]
            for view in blocks:
                tiered.pool.free_block(view.block_id)
            tiered.pool.drain_stream(timeout_s=0.0)
        gen_rep = gen.budget.report()
        emb_rep = emb.budget.report()
        assert gen_rep.effective_held_bytes == 2 * BLOCK_BYTES
        assert gen_rep.compressible_applied_bytes == 0
        assert emb_rep.effective_held_bytes == 0
        assert emb_rep.compressible_applied_bytes == 2 * BLOCK_BYTES
        assert emb_rep.over_bytes == 0 and gen_rep.over_bytes == 0
        gen_verdict = gen.budget.admit(BLOCK_BYTES, purpose=Purpose.ACTIVATION)
        emb_verdict = emb.budget.admit(BLOCK_BYTES, purpose=Purpose.ACTIVATION)
        assert gen_verdict.admitted is False, "生成式：可复用量不当余量，不压并发容量"
        assert emb_verdict.admitted is True, "向量化：纯余量可压，放行"

    def test_观察区里的超封顶也照样触发仲裁_结果如实(self, device_backend, tier_backend):
        """分区不是触发门限：总占用低但单标签超封顶，照样调池；在用块不让 ⇒ 如实记未解决。"""
        policy = _policy(total_blocks=8, caps={Purpose.KV_CACHE: 1})
        tiered = _tiered(device_backend, tier_backend, policy=policy)
        alloc_kv_blocks(tiered.pool, tier_backend, 2)
        scratch = [
            tiered.pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.SCRATCH)
            for _ in range(2)
        ]
        for view in scratch:
            tiered.pool.free_block(view.block_id)
        tiered.pool.drain_stream(timeout_s=0.0)  # 两块临时工作区进可复用
        rep = tiered.budget.report()
        assert rep.zone is BudgetZone.OBSERVE
        assert rep.over_bytes == BLOCK_BYTES
        out = tiered.budget.arbitrate(allow_tier_offload=False)
        assert out.reclaim is not None
        assert out.reclaim.requested_bytes == BLOCK_BYTES
        assert out.released_by_purpose == {Purpose.SCRATCH: BLOCK_BYTES}
        assert out.met_target is True, "池按 RECLAIM_ORDER 让出了目标量（临时工作区先走）"
        assert out.resolved is False, "KV 在用块超封顶没解决：回收只动可复用，如实记未解决"
        assert out.after.over_bytes == BLOCK_BYTES


# ======================================================================
# 异常
# ======================================================================


class TestError:
    def test_准入参数非法报错(self, device_backend, tier_backend):
        """断言 7 后半：标签不在 Purpose / 字节数非法 ⇒ 报错（与池同一校验口径）。"""
        tiered = _tiered(device_backend, tier_backend, policy=_policy(total_blocks=4))
        with pytest.raises(InvalidArgument, match="Purpose"):
            tiered.budget.admit(BLOCK_BYTES, purpose="KV_CACHE")  # type: ignore[arg-type]
        for bad in (0, -1, True, 1.5, "512"):
            with pytest.raises(InvalidArgument):
                tiered.budget.admit(bad, purpose=Purpose.KV_CACHE)
        with pytest.raises(InvalidArgument):
            tiered.budget.arbitrate(allow_tier_offload="yes")  # type: ignore[arg-type]

    def test_退一级时显式允许分层换出照池口径报NotWired(self, device_backend, tier_backend):
        """断言 8 前半：管理器建失败退一级，arbitrate(allow_tier_offload=True) 照池报 NotWired。"""
        tiered = _tiered(
            device_backend,
            tier_backend,
            policy=_policy(total_blocks=1),
            level2_capacity_bytes=DEVICE_TOTAL,  # = 级一池容量 ⇒ T-8 报错不启
        )
        assert tiered.manager is None
        assert isinstance(tiered.manager_error, TierConfigError)
        assert tiered.budget is not None
        alloc_kv_blocks(tiered.pool, tier_backend, 2)
        with pytest.raises(NotWired, match="管理器尚未挂接"):
            tiered.budget.arbitrate(allow_tier_offload=True)

    def test_退一级时默认口径写进basis可查不静默(self, device_backend, tier_backend):
        """断言 8 后半：allow_tier_offload=None ⇒ 降级口径写进 tier_offload_basis，可查。"""
        tiered = _tiered(
            device_backend,
            tier_backend,
            policy=_policy(total_blocks=1),
            level2_capacity_bytes=DEVICE_TOTAL,
        )
        assert tiered.manager is None
        alloc_kv_blocks(tiered.pool, tier_backend, 2)
        out = tiered.budget.arbitrate()  # allow_tier_offload=None
        assert out.tier_offload is False
        assert "退一级" in out.tier_offload_basis
        assert "NotWired" in out.tier_offload_basis
        assert "tier_offload_unavailable" in {d.key for d in out.degradations}
        assert out.reclaim is not None
        assert out.reclaim.tier_offloaded_bytes == 0
        assert out.met_target is False and out.resolved is False

    def test_独立裁决器_未登记换出回调时默认不许分层换出(self, device_backend):
        """独立用法（create_budget_arbiter）：池没登记换出回调 ⇒ None 解析为不许并给降级说明。"""
        pool = create_pool(
            device_backend,
            form=PoolForm.HANDLE,
            workload=WorkloadType.GENERATIVE,
            tier_spec=TIER_SPEC,
        )
        arbiter = create_budget_arbiter(pool, policy=_policy(total_blocks=1))
        assert isinstance(arbiter, BudgetArbiter)
        pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
        pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
        out = arbiter.arbitrate()
        assert out.tier_offload is False
        assert "未登记换出回调" in out.tier_offload_basis
        assert "tier_offload_unwired" in {d.key for d in out.degradations}
        assert out.reclaim is not None and out.reclaim.tier_offloaded_bytes == 0

    def test_独立裁决器显式允许分层换出而池未接线报NotWired(self, device_backend):
        pool = create_pool(
            device_backend,
            form=PoolForm.HANDLE,
            workload=WorkloadType.GENERATIVE,
            tier_spec=TIER_SPEC,
        )
        arbiter = create_budget_arbiter(pool, policy=_policy(total_blocks=1))
        pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
        pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
        with pytest.raises(NotWired, match="没有接线"):
            arbiter.arbitrate(allow_tier_offload=True)

    def test_预算策略校验与类型守卫(self, device_backend, tier_backend):
        with pytest.raises(InvalidArgument, match="total_bytes"):
            BudgetPolicy(total_bytes=0)
        with pytest.raises(InvalidArgument, match="total_bytes"):
            BudgetPolicy(total_bytes=True)  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument, match="limit_at"):
            BudgetPolicy(total_bytes=BLOCK_BYTES, limit_at=0.95, reclaim_at=0.85)
        with pytest.raises(InvalidArgument, match="limit_at"):
            BudgetPolicy(total_bytes=BLOCK_BYTES, limit_at=0.95, reclaim_at=0.95)
        with pytest.raises(InvalidArgument, match="Purpose"):
            BudgetPolicy(total_bytes=BLOCK_BYTES, per_purpose={"KV_CACHE": 1})  # type: ignore[dict-item]
        with pytest.raises(InvalidArgument, match="非负"):
            BudgetPolicy(total_bytes=BLOCK_BYTES, per_purpose={Purpose.KV_CACHE: -1})
        with pytest.raises(InvalidArgument, match="BudgetPolicy"):
            _tiered(device_backend, tier_backend, policy="not-a-policy")  # type: ignore[arg-type]
        pool = create_pool(
            device_backend,
            form=PoolForm.HANDLE,
            workload=WorkloadType.GENERATIVE,
            tier_spec=TIER_SPEC,
        )
        with pytest.raises(InvalidArgument, match="BudgetPolicy"):
            create_budget_arbiter(pool, policy="nope")  # type: ignore[arg-type]
        with pytest.raises(InvalidArgument, match="池实例"):
            create_budget_arbiter("not-a-pool", policy=_policy(total_blocks=1))  # type: ignore[arg-type]


# ======================================================================
# 结构纪律（断言 9）
# ======================================================================


class TestStructure:
    def test_预算模块源码不出现芯片字样(self):
        offenders: list[str] = []
        for path in sorted(ASSEMBLY_DIR.glob("*.py")):
            if path.name == "registry.py":
                continue
            source = path.read_text(encoding="utf-8")
            for word in BANNED_CHIP_WORDS:
                if word in source:
                    offenders.append(f"{path.name} 出现 {word!r}")
        assert offenders == [], f"装配层出现芯片字样：{offenders}"

    def test_预算模块不import分层存储(self):
        """池不 import 分层；预算模块（装配层）也不直接 import 管理器 —— 只经池的对外口。"""
        tree = ast.parse((ASSEMBLY_DIR / "budget.py").read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
            elif isinstance(node, ast.ImportFrom) and node.level:
                imported.append("." * node.level + (node.module or ""))
        assert not [n for n in imported if "tiering" in n], imported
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
