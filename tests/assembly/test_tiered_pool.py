"""装配层（三段接通）的单测：正常 / 边界 / 异常 / 结构四组，全部主机可跑。

钉的是 `tasks/T-070` S2 派工单列的 10 条断言（施工图 = 2026-12-31 S1 测绘报告问 12）：

| # | 断言 | 用例 |
|---|---|---|
| 1 | 装配完成后 `reclaim(allow_tier_offload=True)` 不再抛 `NotWired` | `TestNormal` 第 1 条 |
| 2 | `pool.query_capability().tier_offload_wired is True` | `TestNormal` 第 2 条 |
| 3 | `manager.query_tier_capability().tier3_backend_registered is False` | `TestNormal` 第 3 条 |
| 4 | 一次 `reclaim` 只触发一次 `evict`，回报字节等于 `EvictResult.evicted_bytes` | `TestNormal` 第 4 条 |
| 5 | 装配前（管理器未挂接）`reclaim(allow_tier_offload=True)` 仍报 `NotWired`，池账本不坏 | `TestError` 第 1 条 |
| 6 | 换出后级二账本有条目、旧租约失效（`block_view` 抛 `OwnershipViolation`） | `TestNormal` 第 5 条 |
| 7 | 候选里混入 `WEIGHT` / `UNDECLARED` 块时一块都不被换出（T-3） | `TestBoundary` 第 2 条 |
| 8 | 管理器建失败（T-8）时池照常可用，换出仍报 `NotWired` 不崩 | `TestError` 第 2 条 |
| 9 | `close()` 先销毁管理器后销毁池；有在途时不静默丢弃 | `TestError` 第 4、5 条 |
| 10 | `assembly/tiered_pool.py` 源码不出现芯片字样；分层门禁 0 违规 | `TestStructure` |

全部由假后端撑起（池 = `tests/pool/fakes.py` 的 `CompletingBackend`，搬运 = 
`tests/tiering/tier_fakes.py` 的 `FakeTierBackend`），不碰真卡、不 import 框架。

S2b 口径订正（2027-01-01，`tasks/T-070-S2b-派工单-三处口径订正.md`）另钉两条：
未登记的 `backend_id` 在装配期立刻报错（`TestError`）；没给的池侧参数不出现在
`create_pool` 调用里、池用它自己的默认值（`TestBoundary`）。

S4b 口径（2027-01-01，`tasks/T-070-S4b-派工单-注册表核实状态按键登记.md`）另拆一条：
注册表键的核实状态逐键登记（`REGISTRY_KEY_VERIFICATION`，当前仅 `ascend` 已核实），
不再有四键共用的总开关（`TestStructure`）。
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

from flagmemory.assembly import (
    REGISTRY_KEY_VERIFICATION,
    TIER_BACKEND_REGISTRY,
    KvCandidateLedger,
    TieredPool,
    create_tiered_pool,
    resolve_tier_backend,
)
from flagmemory.assembly.tiered_pool import _OffloadBridge
from flagmemory.pool import (
    BlockState,
    InvalidArgument,
    NotWired,
    OwnershipViolation,
    PoolForm,
    PressureLevel,
    Purpose,
    WorkloadType,
    create_pool,
)
from flagmemory.tiering.manager import (
    PromoteResult,
    TierBackend,
    TierConfigError,
    TierError,
    TierUnavailable,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
ASSEMBLY_DIR = REPO_ROOT / "flagmemory" / "assembly"

#: 禁用词表：照抄 `tests/tiering/test_manager.py::TestLayering` 的那一串（芯片名与型号数字）。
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


def _track_all(tiered: TieredPool, blocks) -> None:
    for view in blocks:
        tiered.candidates.track(view.block_id)


# ======================================================================
# 正常
# ======================================================================


class TestNormal:
    def test_装配完成后压力回收不再抛NotWired(self, tiered: TieredPool, tier_backend):
        """断言 1：装配完成后 `reclaim(allow_tier_offload=True)` 真的走到管理器换出。"""
        blocks = alloc_kv_blocks(tiered.pool, tier_backend, N_BLOCKS)
        _track_all(tiered, blocks)
        result = tiered.pool.reclaim(
            pressure=PressureLevel.HIGH, allow_tier_offload=True
        )
        assert result.tier_offloaded_bytes == N_BLOCKS * BLOCK_BYTES
        assert tier_backend.copy_log, "搬运后端一次都没被调到，链路没接上"

    def test_能力视图显示换出回调已接线(self, tiered: TieredPool):
        """断言 2：池侧能力位如实反映「回调登记了」（只看登记与否）。"""
        assert tiered.pool.query_capability().tier_offload_wired is True

    def test_级三留位恒假(self, tiered: TieredPool):
        """断言 3：级三后端留位槽恒假 —— 结构留位，不承诺实现。"""
        cap = tiered.manager.query_tier_capability()
        assert cap.available is True
        assert cap.tier3_backend_registered is False

    def test_一次回收只触发一次evict且字节数对上(self, tiered: TieredPool, tier_backend, monkeypatch):
        """断言 4：池调回调一次 ⇒ 管理器 evict 一次；回报字节 = EvictResult.evicted_bytes。"""
        blocks = alloc_kv_blocks(tiered.pool, tier_backend, N_BLOCKS)
        _track_all(tiered, blocks)
        calls: list[tuple[tuple[int, ...], dict, object]] = []
        real_evict = tiered.manager.evict

        def spy_evict(candidates, **kwargs):
            offered = tuple(candidates)
            outcome = real_evict(offered, **kwargs)
            calls.append((offered, kwargs, outcome))
            return outcome

        monkeypatch.setattr(tiered.manager, "evict", spy_evict)
        result = tiered.pool.reclaim(
            pressure=PressureLevel.HIGH, allow_tier_offload=True
        )
        assert len(calls) == 1, f"一次回收应只触发一次 evict，实际 {len(calls)} 次"
        offered, kwargs, evict_result = calls[0]
        assert kwargs == {"pressure": PressureLevel.HIGH}
        assert set(offered) == {view.block_id for view in blocks}
        assert result.tier_offloaded_bytes == evict_result.evicted_bytes
        assert evict_result.evicted_bytes == N_BLOCKS * BLOCK_BYTES

    def test_换出后级二账本有条目且旧租约失效(self, tiered: TieredPool, tier_backend):
        """断言 6：换出六步的账本先行 —— 级二有条目、级一块已归还（旧租约不可查）。"""
        blocks = alloc_kv_blocks(tiered.pool, tier_backend, N_BLOCKS)
        _track_all(tiered, blocks)
        result = tiered.pool.reclaim(
            pressure=PressureLevel.HIGH, allow_tier_offload=True
        )
        watermark = tiered.manager.query_tier_watermark()
        assert watermark.level2.entry_count == N_BLOCKS
        assert watermark.level2.used_bytes == result.tier_offloaded_bytes
        with pytest.raises(OwnershipViolation):
            tiered.pool.block_view(blocks[0].block_id)
        audit = tiered.manager.query_tier_audit()
        assert audit.evicted_entries == N_BLOCKS
        assert audit.copy_failures == 0

    def test_换入回读与换出前逐字节相同(self, tiered: TieredPool, tier_backend):
        """整条路走通后的回读一致：换入内容 = 换出前级一内容，新旧块号分叉。"""
        blocks = alloc_kv_blocks(tiered.pool, tier_backend, N_BLOCKS)
        _track_all(tiered, blocks)
        tiered.pool.reclaim(pressure=PressureLevel.HIGH, allow_tier_offload=True)
        victim = blocks[0]
        expected = tier_backend.device_blocks[victim.block_id]
        outcome = tiered.manager.promote(f"b{victim.block_id}")
        assert isinstance(outcome, PromoteResult)
        assert outcome.block_id != victim.block_id, "换入应取新块号（租约号不复用）"
        assert tier_backend.device_blocks[outcome.block_id][: outcome.nbytes] == expected
        assert tiered.manager.query_tier_watermark().level2.entry_count == N_BLOCKS - 1


# ======================================================================
# 边界
# ======================================================================


class TestBoundary:
    def test_候选为空时回收照常走通但换出零字节(self, tiered: TieredPool):
        """没有记过任何候选：evict 被调一次、如实回 0，不报错、不当成功换出。"""
        result = tiered.pool.reclaim(
            pressure=PressureLevel.HIGH, allow_tier_offload=True
        )
        assert result.tier_offloaded_bytes == 0
        assert tiered.manager.query_tier_audit().evict_calls == 1
        assert tiered.manager.query_tier_watermark().level2.entry_count == 0

    def test_候选混入权重与未声明标签_一块都不换出_T3(self, tiered: TieredPool):
        """断言 7：永不下放的五类标签（这里取权重与未声明）由管理器拒收，一块都不换出。"""
        weighted = tiered.pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.WEIGHT)
        undeclared = tiered.pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.UNDECLARED)
        tiered.candidates.track(weighted.block_id)
        tiered.candidates.track(undeclared.block_id)
        result = tiered.pool.reclaim(
            pressure=PressureLevel.HIGH, allow_tier_offload=True
        )
        assert result.tier_offloaded_bytes == 0
        assert tiered.manager.query_tier_watermark().level2.entry_count == 0
        assert tiered.pool.block_view(weighted.block_id).state is BlockState.IN_USE
        assert tiered.pool.block_view(undeclared.block_id).state is BlockState.IN_USE

    def test_台账记账幂等且可销账(self):
        ledger = KvCandidateLedger()
        ledger.track(7)
        ledger.track(7)
        ledger.track(9)
        assert ledger.tracked() == (7, 9)
        assert len(ledger) == 2
        ledger.forget(7)
        ledger.forget(404)
        assert ledger.tracked() == (9,)

    @pytest.mark.parametrize("bad", [True, "7", 7.0, None])
    def test_台账只收int块号(self, bad):
        with pytest.raises(InvalidArgument):
            KvCandidateLedger().track(bad)

    def test_台账读时候剔除已失效块号(self, tiered: TieredPool):
        """已归还（租约失效）的块号读候选时自动销账 —— 不会递给管理器一个失效号。"""
        blocks = [
            tiered.pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
            for _ in range(2)
        ]
        _track_all(tiered, blocks)
        tiered.pool.free_block(blocks[1].block_id)
        tiered.pool.drain_stream()
        assert tiered.candidates.kv_block_ids(tiered.pool) == (blocks[0].block_id,)
        assert tiered.candidates.tracked() == (blocks[0].block_id,)

    def test_未给搬运后端时按注册表查表装配(self):
        """注册表是可选便捷口：后端标识落在表里就不必显式传 tier_backend（键为未核实取值）。"""
        device = make_device_backend(name="ascend")
        assembled = create_tiered_pool(
            device,
            form=PoolForm.HANDLE,
            workload=WorkloadType.GENERATIVE,
            tier_spec=TIER_SPEC,
            level2_capacity_bytes=LEVEL2_CAP,
        )
        assert assembled.manager is not None and assembled.manager_error is None
        assert assembled.registration is not None
        assert assembled.registration.backend_id == "ascend"
        assert assembled.registration.probed is not None
        assembled.close()

    def test_不传池侧参数时不给create_pool塞值_池用它自己的默认值(
        self, device_backend, tier_backend, monkeypatch
    ):
        """S2b 裁定 c：没给的池侧参数不出现在 create_pool 调用里（不复述池的默认值）。"""
        import flagmemory.assembly.tiered_pool as assembly_module
        from flagmemory.pool import create_pool as real_create_pool

        recorded: dict[str, object] = {}

        def spy_create_pool(backend, **kwargs):
            recorded.update(kwargs)
            return real_create_pool(backend, **kwargs)

        monkeypatch.setattr(assembly_module, "create_pool", spy_create_pool)
        assembled = create_tiered_pool(
            device_backend,
            tier_spec=TIER_SPEC,
            level2_capacity_bytes=LEVEL2_CAP,
            tier_backend=tier_backend,
        )
        for name in ("device_index", "form", "workload", "base_allocator"):
            assert name not in recorded, (
                f"{name} 没传却被装配层塞进了 create_pool 调用：{recorded}"
            )
        assert set(recorded) == {"offload_callback", "tier_spec"}
        assert recorded["tier_spec"] is TIER_SPEC
        assert assembled.manager is not None and assembled.manager_error is None
        assembled.close()

        # 对照：调用方真正给了的池侧参数仍要原样传下去（None 哨兵不是吞参数）。
        recorded.clear()
        explicit = create_tiered_pool(
            device_backend,
            device_index=0,
            form=PoolForm.HANDLE,
            workload=WorkloadType.GENERATIVE,
            tier_spec=TIER_SPEC,
            level2_capacity_bytes=LEVEL2_CAP,
            tier_backend=tier_backend,
        )
        assert recorded["device_index"] == 0
        assert recorded["form"] is PoolForm.HANDLE
        assert recorded["workload"] is WorkloadType.GENERATIVE
        assert recorded["tier_spec"] is TIER_SPEC
        assert "base_allocator" not in recorded
        explicit.close()


# ======================================================================
# 异常
# ======================================================================


class TestError:
    def test_未登记的标识装配期就报错_错误信息带键名和已有键(self):
        """S2b 裁定 b：查表失败＝调用方写错，属编程错误 ⇒ 装配期立刻抛错，不退一级。"""
        device = make_device_backend(name="kunlunxin-like")
        with pytest.raises(TierUnavailable) as excinfo:
            create_tiered_pool(
                device,
                form=PoolForm.HANDLE,
                workload=WorkloadType.GENERATIVE,
                tier_spec=TIER_SPEC,
                level2_capacity_bytes=LEVEL2_CAP,
                policy=DEFAULT_POLICY,
            )
        message = str(excinfo.value)
        assert "kunlunxin-like" in message, "错误信息要带上那个未登记的键名"
        for known in TIER_BACKEND_REGISTRY:
            assert known in message, f"错误信息要带上注册表已有的键 {known!r}"
        assert "不在装配层注册表" in message

    def test_装配前壳未挂接仍报NotWired且池账本不坏(self, device_backend):
        """断言 5：管理器还没挂接（或没建成）时，回调报 NotWired 而不是静默返回 0。"""
        bridge = _OffloadBridge(KvCandidateLedger(), PressureLevel.HIGH)
        assert bridge.attached is False
        pool = create_pool(
            device_backend,
            form=PoolForm.HANDLE,
            workload=WorkloadType.GENERATIVE,
            tier_spec=TIER_SPEC,
            offload_callback=bridge,
        )
        assert pool.query_capability().tier_offload_wired is True
        view = pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.ACTIVATION)
        pool.free_block(view.block_id)
        pool.drain_stream()

        with pytest.raises(NotWired, match="尚未挂接"):
            pool.reclaim(pressure=PressureLevel.HIGH, allow_tier_offload=True)

        # 回调炸在进程内回收之前：可复用块原封未动，池后续操作照常。
        assert pool.query_fragmentation().watermark.pool_reusable == BLOCK_BYTES
        after = pool.reclaim(pressure=PressureLevel.HIGH)
        assert after.released_bytes == BLOCK_BYTES and after.met_target is True

    def test_管理器建失败_级二容量不够_池照常可用_换出仍报NotWired(self, device_backend, tier_backend):
        """断言 8：级二容量不大于级一池容量（T-8）⇒ 退一级，不抛、不崩。"""
        assembled = create_tiered_pool(
            device_backend,
            form=PoolForm.HANDLE,
            workload=WorkloadType.GENERATIVE,
            tier_spec=TIER_SPEC,
            level2_capacity_bytes=DEVICE_TOTAL,  # = 级一池容量 ⇒ T-8 报错不启
            policy=DEFAULT_POLICY,
            tier_backend=tier_backend,
        )
        assert assembled.manager is None and assembled.registration is None
        assert isinstance(assembled.manager_error, TierConfigError)
        assert "T-8" in str(assembled.manager_error)

        # 池照常可用：分配 / 归还 / 压力回收都走得通
        view = assembled.pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.KV_CACHE)
        tier_backend.device_blocks[view.block_id] = b"y" * BLOCK_BYTES
        assembled.candidates.track(view.block_id)
        with pytest.raises(NotWired, match="尚未挂接"):
            assembled.pool.reclaim(pressure=PressureLevel.HIGH, allow_tier_offload=True)
        return_view = assembled.pool.alloc_on_stream(BLOCK_BYTES, purpose=Purpose.ACTIVATION)
        assembled.pool.free_block(return_view.block_id)
        assembled.pool.drain_stream()
        plain = assembled.pool.reclaim(pressure=PressureLevel.HIGH)
        assert plain.released_bytes == BLOCK_BYTES and plain.met_target is True
        assembled.pool.free_block(view.block_id)
        assembled.pool.drain_stream()
        assembled.close()
        assert assembled.pool.destroyed is True

    def test_搬运后端标识与池不一致_退一级(self, device_backend, tier_backend):
        """管理器建池期会核「后端标识 == 池的 backend_name」：不一致 ⇒ TierError 退一级。"""
        assembled = create_tiered_pool(
            device_backend,
            form=PoolForm.HANDLE,
            workload=WorkloadType.GENERATIVE,
            tier_spec=TIER_SPEC,
            level2_capacity_bytes=LEVEL2_CAP,
            policy=DEFAULT_POLICY,
            tier_backend=type(tier_backend)(
                backend_id="some-other-backend"
            ),
        )
        assert assembled.manager is None
        assert isinstance(assembled.manager_error, TierError)
        assembled.close()

    def test_压力口径不是PressureLevel_建池前就报错(self, device_backend, tier_backend):
        with pytest.raises(InvalidArgument, match="reclaim_pressure"):
            create_tiered_pool(
                device_backend,
                form=PoolForm.HANDLE,
                workload=WorkloadType.GENERATIVE,
                tier_spec=TIER_SPEC,
                level2_capacity_bytes=LEVEL2_CAP,
                tier_backend=tier_backend,
                reclaim_pressure="HIGH",  # type: ignore[arg-type]
            )

    def test_close先销毁管理器后销毁池(self, tiered: TieredPool, monkeypatch):
        """断言 9：顺序固定；重复调用返回第一次报告（幂等）。"""
        import flagmemory.assembly.tiered_pool as assembly_module

        events: list[str] = []
        real_destroy_manager = assembly_module.destroy_tier_manager

        def spy_destroy_manager(manager, **kwargs):
            events.append("manager")
            return real_destroy_manager(manager, **kwargs)

        monkeypatch.setattr(assembly_module, "destroy_tier_manager", spy_destroy_manager)
        real_destroy_pool = tiered.pool.destroy_pool

        def spy_destroy_pool(**kwargs):
            events.append("pool")
            return real_destroy_pool(**kwargs)

        monkeypatch.setattr(tiered.pool, "destroy_pool", spy_destroy_pool)

        report = tiered.close()
        assert events == ["manager", "pool"]
        assert tiered.manager.destroyed is True
        assert tiered.pool.destroyed is True
        assert report.tier is not None and report.tier.timed_out is False
        assert report.pool.completed is True
        assert tiered.close() is report
        assert events == ["manager", "pool"]

    def test_close有在途搬运时不静默丢弃_排空后重试成功(self, tiered: TieredPool, tier_backend):
        """断言 9 后半：有在途 ⇒ 抛错且两级都不标销毁；排空后重试可关。"""
        blocks = alloc_kv_blocks(tiered.pool, tier_backend, 2)
        tier_backend.never_confirm = True
        receipt = tiered.manager.evict_async(
            [view.block_id for view in blocks], pressure=PressureLevel.HIGH
        )
        assert receipt.scheduled_entries, "用例要造的在途搬运没发起成功"

        with pytest.raises(TierError, match="在途"):
            tiered.close(wait_for_drain=False)
        assert tiered.manager.destroyed is False
        assert tiered.pool.destroyed is False

        # 确认恢复后重试：管理器排空在途、池随后安全关闭
        tier_backend.never_confirm = False
        report = tiered.close(wait_for_drain=True, timeout_s=1.0)
        assert tiered.manager.destroyed is True
        assert tiered.pool.destroyed is True
        assert report.tier is not None and report.tier.timed_out is False
        assert report.tier.in_flight == ()


# ======================================================================
# 结构纪律（断言 10）
# ======================================================================


class TestStructure:
    def test_装配层源码不出现芯片字样_注册表除外(self):
        """芯片名只许出现在 `assembly/registry.py` 一个装配层文件里。"""
        offenders: list[str] = []
        for path in sorted(ASSEMBLY_DIR.glob("*.py")):
            if path.name == "registry.py":
                continue
            source = path.read_text(encoding="utf-8")
            for word in BANNED_CHIP_WORDS:
                if word in source:
                    offenders.append(f"{path.name} 出现 {word!r}")
        assert offenders == [], f"装配层出现芯片字样：{offenders}"

    def test_芯片分派表就在registry文件里(self):
        source = (ASSEMBLY_DIR / "registry.py").read_text(encoding="utf-8")
        assert "TIER_BACKEND_REGISTRY" in source
        assert len(TIER_BACKEND_REGISTRY) == 4

    def test_注册表核实状态按键登记_仅ascend已核实(self):
        """核实状态逐键登记，不是四键共用的同一个布尔（ADR-0054 §9：证据到哪说到哪）。"""
        source = (ASSEMBLY_DIR / "registry.py").read_text(encoding="utf-8")
        assert "REGISTRY_KEYS_VERIFIED" not in source, "四键共用的总开关已拆除，不许回潮"
        assert set(REGISTRY_KEY_VERIFICATION) == set(TIER_BACKEND_REGISTRY)
        flags = list(REGISTRY_KEY_VERIFICATION.values())
        assert all(isinstance(flag, bool) for flag in flags)
        assert set(flags) == {True, False}, (
            "四个键的核实状态不应是同一个布尔（当前只核实过 ascend 一家）"
        )
        assert {k for k, v in REGISTRY_KEY_VERIFICATION.items() if v} == {"ascend"}

    def test_注册表存字符串路径_模块顶层不import接线层(self):
        """表里是「模块:类名」字符串；registry.py 的 import 区不得出现 backends 包。"""
        tree = ast.parse(
            (ASSEMBLY_DIR / "registry.py").read_text(encoding="utf-8")
        )
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        assert imported, "registry.py 应当至少 import importlib"
        assert not [
            name for name in imported if name.startswith("flagmemory.tiering.backends")
        ], f"registry.py 在顶层 import 了接线层：{imported}"
        for spec in TIER_BACKEND_REGISTRY.values():
            module_name, separator, class_name = spec.partition(":")
            assert separator == ":" and module_name and class_name
            assert module_name.startswith("flagmemory.tiering.backends.")

    def test_注册表未登记标识报错不静默退化(self):
        with pytest.raises(TierUnavailable, match="不在装配层注册表"):
            resolve_tier_backend("no-such-backend-id")

    @pytest.mark.parametrize("backend_id", sorted(TIER_BACKEND_REGISTRY))
    def test_注册表四个键都能解析出TierBackend协议实现(self, backend_id: str):
        """接线层模块顶层零框架依赖，主机侧就能查表构造（不 bind、不碰真卡）。"""
        adapter = resolve_tier_backend(backend_id)
        assert isinstance(adapter, TierBackend)
        assert adapter.backend_id == backend_id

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
