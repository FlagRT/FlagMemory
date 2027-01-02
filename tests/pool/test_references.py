"""共享持有引用计数（池层）：多持有者共享、归还门禁、失效与屏障。全部不依赖真卡。

判据来源：设计文档 2.1 字段概念 / 2.2 迁移表归还前置 / 4.1 操作 16..19 与不变量
`I-1` / `I-5` / `I-10`。当前只启用 `RefKind.HOLDER` 一种引用。
"""

from __future__ import annotations

import pytest

from flagmemory.caps.capabilities import L0_CAPABILITIES, L1_CAPABILITIES
from flagmemory.caps.fake import FakeBackend, FakeStream
from flagmemory.pool import (
    BlockRefView,
    BlockReferenced,
    BlockState,
    InvalidArgument,
    LeakDetected,
    OwnershipViolation,
    PoolForm,
    Purpose,
    RefKind,
    ReferenceView,
    TierSpec,
    create_pool,
)
from fakes import CompletingBackend, ObservingBackend


class _StreamControlledBackend(FakeBackend):
    """事件按流手动完成：用来验证屏障等全部相关流。"""

    def __init__(self) -> None:
        super().__init__(
            name="stream-controlled", declared=frozenset(L0_CAPABILITIES | L1_CAPABILITIES)
        )
        self.events_by_stream: dict[int, list] = {}

    def record_event(self, event, stream) -> None:
        super().record_event(event, stream)
        self.events_by_stream.setdefault(stream.stream_id, []).append(event)

    def complete_stream(self, stream_id: int) -> None:
        for event in self.events_by_stream.get(stream_id, []):
            event.completed = True


class _MutableObserveBackend(ObservingBackend):
    """上下文观测值可变：用来把在用块推进到归属校验失败（转隔离）。"""

    def __init__(self) -> None:
        super().__init__(
            name="mutable-observe", declared=frozenset(L0_CAPABILITIES | L1_CAPABILITIES)
        )
        self.context_token = ("ctx", 0)

    def observe_context(self, device_index: int = 0):
        return self.context_token


class TestNormal:
    """出口判据 1 与 2：共享时挡归还；逐个交还归零后走既有路径。"""

    def test_两个持有者共享时归还被拒且块与租约不变(self, handle_pool):
        view = handle_pool.alloc_on_stream(1 << 20, purpose=Purpose.ACTIVATION)
        h1 = handle_pool.acquire_block_reference(view.block_id)
        h2 = handle_pool.acquire_block_reference(view.block_id)

        assert isinstance(h1, ReferenceView) and isinstance(h2, ReferenceView)
        assert h1.reference_id != h2.reference_id
        assert h1.block_id == view.block_id and h1.storage_id == view.storage_id
        assert h1.kind is RefKind.HOLDER and h1.stream_id is None

        with pytest.raises(BlockReferenced) as exc:
            handle_pool.free_block(view.block_id)
        assert exc.value.block_id == view.block_id
        assert exc.value.holders == 2

        # 块仍在用、租约未撤销、未隔离、未进待回收
        assert handle_pool.block_view(view.block_id).state is BlockState.IN_USE
        assert handle_pool.access_block(view.block_id) is not None
        assert handle_pool.verify_block_ownership(view.block_id).ledger_ok is True
        audit = handle_pool.query_audit()
        assert audit.pending_depth == 0 and audit.quarantined_blocks == 0
        refs = {r.block_id: r for r in handle_pool.query_references()}
        assert isinstance(refs[view.block_id], BlockRefView)
        assert refs[view.block_id].holders == 2
        assert refs[view.block_id].state is BlockState.IN_USE
        assert handle_pool.access_referenced_block(h1.reference_id) == handle_pool.access_block(
            view.block_id
        )

        handle_pool.release_block_reference(h1.reference_id)
        handle_pool.release_block_reference(h2.reference_id)
        handle_pool.free_block(view.block_id)
        assert handle_pool.drain_stream().promoted_blocks == 1
        handle_pool.destroy_pool()

    def test_逐个交还归零后归还走既有路径(self, handle_pool):
        view = handle_pool.alloc_on_stream(1 << 20, purpose=Purpose.ACTIVATION)
        h1 = handle_pool.acquire_block_reference(view.block_id)
        h2 = handle_pool.acquire_block_reference(view.block_id)

        first = handle_pool.release_block_reference(h1.reference_id)
        assert first.state is BlockState.IN_USE
        with pytest.raises(BlockReferenced) as exc:
            handle_pool.free_block(view.block_id)
        assert exc.value.holders == 1

        last = handle_pool.release_block_reference(h2.reference_id)
        assert last.state is BlockState.IN_USE  # 归零不自动改变块状态

        pending = handle_pool.free_block(view.block_id)
        assert pending.state is BlockState.PENDING_RECYCLE
        result = handle_pool.drain_stream()
        assert result.promoted_blocks == 1
        assert handle_pool._ledger._blocks[view.storage_id].state is BlockState.REUSABLE

        # 下一次分配复用同一底座、发新租约号；旧租约凭据永久失效
        nxt = handle_pool.alloc_on_stream(1 << 20, purpose=Purpose.ACTIVATION)
        assert nxt.storage_id == view.storage_id and nxt.block_id != view.block_id
        with pytest.raises(OwnershipViolation):
            handle_pool.free_block(view.block_id)

        handle_pool.free_block(nxt.block_id)
        handle_pool.drain_stream()
        reclaimed = handle_pool.reclaim(target_bytes=1 << 20)
        assert reclaimed.released_blocks == 1
        assert handle_pool.destroy_pool().leaked == ()


class TestBoundary:
    """边界：重复 / 失效 / 跨池凭据一律违例且不改块；参数非法拒绝。"""

    def test_重复交还与失效凭据一律违例且不改块(self, handle_pool):
        view = handle_pool.alloc_on_stream(1 << 20, purpose=Purpose.ACTIVATION)
        ref = handle_pool.acquire_block_reference(view.block_id)
        handle_pool.release_block_reference(ref.reference_id)

        with pytest.raises(OwnershipViolation):
            handle_pool.release_block_reference(ref.reference_id)
        with pytest.raises(OwnershipViolation):
            handle_pool.access_referenced_block(ref.reference_id)
        with pytest.raises(OwnershipViolation):
            handle_pool.release_block_reference(999_999_999)
        with pytest.raises(OwnershipViolation):
            handle_pool.access_referenced_block(999_999_999)
        assert handle_pool.block_view(view.block_id).state is BlockState.IN_USE
        assert {r.block_id: r for r in handle_pool.query_references()}[view.block_id].holders == 0
        handle_pool.free_block(view.block_id)
        handle_pool.drain_stream()
        handle_pool.destroy_pool()

    def test_跨池引用凭据不改任何块(self, handle_pool, tier_spec: TierSpec):
        a_view = handle_pool.alloc_on_stream(1 << 20, purpose=Purpose.ACTIVATION)
        b_backend = CompletingBackend(
            name="other-pool", declared=frozenset(L0_CAPABILITIES | L1_CAPABILITIES)
        )
        other = create_pool(b_backend, form=PoolForm.HANDLE, tier_spec=tier_spec)
        b_view = other.alloc_on_stream(1 << 20, purpose=Purpose.ACTIVATION)
        b_ref = other.acquire_block_reference(b_view.block_id)

        for action in (handle_pool.release_block_reference, handle_pool.access_referenced_block):
            with pytest.raises(OwnershipViolation):
                action(b_ref.reference_id)

        # 两边的块与凭据都不受影响
        assert handle_pool.block_view(a_view.block_id).state is BlockState.IN_USE
        assert other.block_view(b_view.block_id).state is BlockState.IN_USE
        assert {r.block_id: r for r in other.query_references()}[b_view.block_id].holders == 1
        assert other.access_referenced_block(b_ref.reference_id) is not None

        handle_pool.free_block(a_view.block_id)
        handle_pool.drain_stream()
        handle_pool.destroy_pool()
        other.release_block_reference(b_ref.reference_id)
        other.free_block(b_view.block_id)
        other.drain_stream()
        other.destroy_pool()

    def test_引用操作参数与入口边界(self, handle_pool):
        view = handle_pool.alloc_on_stream(1 << 20, purpose=Purpose.ACTIVATION)
        with pytest.raises(InvalidArgument):
            handle_pool.acquire_block_reference(view.block_id, kind="HOLDER")
        with pytest.raises(InvalidArgument):
            handle_pool.acquire_block_reference(view.block_id, stream_id=404)
        assert {r.block_id: r for r in handle_pool.query_references()}[view.block_id].holders == 0

        handle_pool.free_block(view.block_id)
        with pytest.raises(OwnershipViolation):
            handle_pool.acquire_block_reference(view.block_id)
        handle_pool.drain_stream()
        handle_pool.destroy_pool()


class TestBarrier:
    """出口判据 4：持有者登记过的流并入屏障等待集合（屏障逻辑未改）。"""

    def test_持有者登记的流并入屏障等待集合(self, tier_spec: TierSpec):
        backend = _StreamControlledBackend()
        pool = create_pool(backend, form=PoolForm.HANDLE, tier_spec=tier_spec)
        view = pool.alloc_on_stream(1 << 20, purpose=Purpose.ACTIVATION)
        holder_stream = pool.register_stream(FakeStream(stream_id=31))
        ref = pool.acquire_block_reference(view.block_id, stream_id=holder_stream)
        assert ref.stream_id == holder_stream
        pool.release_block_reference(ref.reference_id)

        # borrowers 维持原语义：引用登记不改跨流借用集
        assert pool.block_view(view.block_id).borrowers == frozenset()

        pool.free_block(view.block_id)
        # 只完成所属流的事件：仍等待持有者登记流，不放行
        backend.complete_stream(0)
        result = pool.drain_stream(timeout_s=0.0)
        assert result.still_pending == 1 and result.promoted_blocks == 0
        # 持有者流的事件也确认后才离开待回收
        backend.complete_stream(31)
        result = pool.drain_stream(timeout_s=0.0)
        assert result.promoted_blocks == 1
        assert pool._ledger._blocks[view.storage_id].state is BlockState.REUSABLE
        pool.destroy_pool()


class TestLifecycle:
    """出口判据 5 与 6：销毁泄漏不静默释放；隔离后旧引用凭据失效。"""

    def test_销毁时仍有引用的块进泄漏清单且计数可查(self, handle_pool):
        view = handle_pool.alloc_on_stream(1 << 20, purpose=Purpose.ACTIVATION)
        keep = handle_pool.acquire_block_reference(view.block_id)

        with pytest.raises(LeakDetected) as exc:
            handle_pool.destroy_pool()
        report = exc.value.report
        assert [b.block_id for b in report.leaked] == [view.block_id]
        assert report.completed is False and report.closing is True

        refs = {r.block_id: r for r in handle_pool.query_references()}
        assert refs[view.block_id].holders == 1
        assert refs[view.block_id].state is BlockState.IN_USE
        assert handle_pool._ledger._blocks[view.storage_id].state is BlockState.IN_USE

        # 池不静默释放：交还引用后创建者仍可归还并完成关闭
        handle_pool.release_block_reference(keep.reference_id)
        handle_pool.free_block(view.block_id)
        handle_pool.drain_stream()
        final = handle_pool.destroy_pool()
        assert final.completed is True
        assert final.leaked == ()

    def test_隔离后旧引用凭据全部失效(self, tier_spec: TierSpec):
        backend = _MutableObserveBackend()
        pool = create_pool(backend, form=PoolForm.HANDLE, tier_spec=tier_spec)
        view = pool.alloc_on_stream(1 << 20, purpose=Purpose.ACTIVATION)
        ref = pool.acquire_block_reference(view.block_id)

        backend.context_token = ("ctx-moved", 0)
        with pytest.raises(OwnershipViolation):
            pool.free_block(view.block_id)  # 归属校验失败 → 转隔离
        assert pool._ledger._blocks[view.storage_id].state is BlockState.QUARANTINED

        with pytest.raises(OwnershipViolation):
            pool.release_block_reference(ref.reference_id)
        with pytest.raises(OwnershipViolation):
            pool.access_referenced_block(ref.reference_id)
        refs = {r.block_id: r for r in pool.query_references()}
        assert refs[view.block_id].holders == 0
        assert refs[view.block_id].state is BlockState.QUARANTINED
        assert pool.query_audit().quarantined_blocks == 1
