"""装配层类型存根与实现必须一致。这条进 CI。全部不依赖真卡。

与 `test_stub_matches_impl.py`（池的 15 条）与 `test_tier_stub_matches_impl.py`（分层
存储 10 条）同一套做法：核对形参名、形参种类、有无缺省值、有无返回标注；不比对标注的
字面文本。存根一旦与实现漂移，CI 变红。

装配层的对外面：入口函数 `create_tiered_pool`、句柄类 `TieredPool`、KV 候选块号
台账 `KvCandidateLedger`、芯片分派表的查表口 `resolve_tier_backend`，按用途标签的
预算仲裁面（`BudgetPolicy` / `BudgetZone` / `BudgetReport` / `AdmissionVerdict` /
`BudgetArbitrationReport` / `BudgetArbiter` / `create_budget_arbiter`），以及碎片整理
独立入口（`FragmentationPolicy` / `FragmentationReport` / `CompactionReport` /
`FragmentationController` / `create_fragmentation_controller`）。
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

from flagmemory.assembly import (
    REGISTRY_KEY_VERIFICATION,
    TIER_BACKEND_REGISTRY,
    AdmissionVerdict,
    BudgetArbitrationReport,
    BudgetArbiter,
    BudgetPolicy,
    BudgetReport,
    BudgetZone,
    CompactionReport,
    FragmentationController,
    FragmentationPolicy,
    FragmentationReport,
    KvCandidateLedger,
    TieredCloseReport,
    TieredPool,
    create_budget_arbiter,
    create_fragmentation_controller,
    create_tiered_pool,
    resolve_tier_backend,
)

STUB_PATH = (
    Path(__file__).resolve().parent.parent.parent
    / "flagmemory"
    / "interfaces"
    / "assembly.pyi"
)

#: 装配层对外的模块级函数
MODULE_FUNCTIONS = (
    "create_tiered_pool",
    "resolve_tier_backend",
    "create_budget_arbiter",
    "create_fragmentation_controller",
)

#: 台账类的方法（含属性访问的形状）
LEDGER_OPERATIONS = (
    "__init__",
    "__len__",
    "track",
    "forget",
    "tracked",
    "kv_block_ids",
)

#: 句柄类的方法
HANDLE_OPERATIONS = ("close",)

#: 预算仲裁器的方法
ARBITER_OPERATIONS = ("__init__", "policy", "report", "admit", "arbitrate")

#: 预算仲裁面的数据类（存根字段集合须与实现的 dataclass 字段集合一致）
BUDGET_RECORDS = (
    ("BudgetPolicy", BudgetPolicy),
    ("BudgetReport", BudgetReport),
    ("AdmissionVerdict", AdmissionVerdict),
    ("BudgetArbitrationReport", BudgetArbitrationReport),
)

#: 碎片整理控制器的方法
CONTROLLER_OPERATIONS = ("__init__", "policy", "report", "should_compact", "compact")

#: 碎片整理面的数据类
FRAGMENTATION_RECORDS = (
    ("FragmentationPolicy", FragmentationPolicy),
    ("FragmentationReport", FragmentationReport),
    ("CompactionReport", CompactionReport),
)


def _stub_class_fields(name: str) -> set[str]:
    for node in _stub_tree().body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return {
                item.target.id
                for item in node.body
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
            }
    raise AssertionError(f"存根里没有类 {name}")


def _stub_tree() -> ast.Module:
    return ast.parse(STUB_PATH.read_text(encoding="utf-8"), filename=str(STUB_PATH))


def _shape_from_stub(node: ast.FunctionDef) -> tuple[tuple[tuple[str, str, bool], ...], bool]:
    args = node.args
    shape: list[tuple[str, str, bool]] = []
    positional = list(args.posonlyargs) + list(args.args)
    defaults_start = len(positional) - len(args.defaults)
    for i, arg in enumerate(positional):
        kind = "POSITIONAL_ONLY" if arg in args.posonlyargs else "POSITIONAL_OR_KEYWORD"
        shape.append((arg.arg, kind, i >= defaults_start))
    if args.vararg:
        shape.append((args.vararg.arg, "VAR_POSITIONAL", False))
    for arg, default in zip(args.kwonlyargs, args.kw_defaults):
        shape.append((arg.arg, "KEYWORD_ONLY", default is not None))
    if args.kwarg:
        shape.append((args.kwarg.arg, "VAR_KEYWORD", False))
    return tuple(shape), node.returns is not None


def _shape_from_impl(func) -> tuple[tuple[tuple[str, str, bool], ...], bool]:
    signature = inspect.signature(func)
    shape = tuple(
        (name, param.kind.name, param.default is not inspect.Parameter.empty)
        for name, param in signature.parameters.items()
    )
    return shape, signature.return_annotation is not inspect.Signature.empty


def _class_functions(name: str) -> dict[str, ast.FunctionDef]:
    found: dict[str, ast.FunctionDef] = {}
    for node in _stub_tree().body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    found[item.name] = item
    return found


def _stub_functions() -> dict[str, ast.FunctionDef]:
    found: dict[str, ast.FunctionDef] = {}
    for node in _stub_tree().body:
        if isinstance(node, ast.FunctionDef):
            found[node.name] = node
    return found


def _properties_of(name: str) -> set[str]:
    return {
        item.name
        for item in _class_functions(name).values()
        if any(
            isinstance(d, ast.Name) and d.id == "property"
            for d in item.decorator_list
        )
    }


def _impl_function(name: str):
    module_functions = {
        "create_tiered_pool": create_tiered_pool,
        "resolve_tier_backend": resolve_tier_backend,
        "create_budget_arbiter": create_budget_arbiter,
        "create_fragmentation_controller": create_fragmentation_controller,
    }
    return module_functions[name]


class TestNormal:
    def test_存根文件在该在的地方(self):
        assert STUB_PATH.is_file()

    @pytest.mark.parametrize("operation", MODULE_FUNCTIONS)
    def test_模块级函数都在存根里(self, operation: str):
        assert operation in _stub_functions(), f"存根里缺对外入口 {operation}"

    @pytest.mark.parametrize("operation", MODULE_FUNCTIONS)
    def test_模块级函数的形参形状与实现一致(self, operation: str):
        stub_shape, stub_has_return = _shape_from_stub(_stub_functions()[operation])
        impl_shape, impl_has_return = _shape_from_impl(_impl_function(operation))
        assert stub_shape == impl_shape, (
            f"{operation} 的形参与存根不一致：\n  存根 {stub_shape}\n  实现 {impl_shape}"
        )
        assert stub_has_return is impl_has_return is True, f"{operation} 缺返回标注"

    @pytest.mark.parametrize("operation", LEDGER_OPERATIONS)
    def test_台账方法的形参形状与实现一致(self, operation: str):
        stub_shape, stub_has_return = _shape_from_stub(
            _class_functions("KvCandidateLedger")[operation]
        )
        impl_shape, impl_has_return = _shape_from_impl(
            getattr(KvCandidateLedger, operation)
        )
        assert stub_shape == impl_shape, (
            f"KvCandidateLedger.{operation} 的形参与存根不一致：\n"
            f"  存根 {stub_shape}\n  实现 {impl_shape}"
        )
        assert stub_has_return is impl_has_return is True

    @pytest.mark.parametrize("operation", HANDLE_OPERATIONS)
    def test_句柄方法的形参形状与实现一致(self, operation: str):
        stub_shape, stub_has_return = _shape_from_stub(
            _class_functions("TieredPool")[operation]
        )
        impl_shape, impl_has_return = _shape_from_impl(getattr(TieredPool, operation))
        assert stub_shape == impl_shape, (
            f"TieredPool.{operation} 的形参与存根不一致：\n"
            f"  存根 {stub_shape}\n  实现 {impl_shape}"
        )
        assert stub_has_return is impl_has_return is True

    def test_句柄的只读属性与实现对得上(self):
        declared = _properties_of("TieredPool")
        assert declared == {
            "pool",
            "manager",
            "registration",
            "manager_error",
            "candidates",
            "budget",
            "compactor",
        }
        for name in declared:
            assert isinstance(getattr(TieredPool, name), property), f"{name} 在实现里不是只读属性"

    def test_收尾报告的字段与实现对得上(self):
        declared = {
            item.target.id
            for item in _stub_tree().body
            if isinstance(item, ast.ClassDef) and item.name == "TieredCloseReport"
            for item in item.body
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
        }
        assert declared == {"tier", "pool"}
        assert TieredCloseReport.__dataclass_fields__.keys() == {"tier", "pool"}

    def test_模块级常量在存根里登记了(self):
        annotations = {
            item.target.id: item
            for item in _stub_tree().body
            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
        }
        assert "REGISTRY_KEY_VERIFICATION" in annotations
        assert "TIER_BACKEND_REGISTRY" in annotations
        assert set(REGISTRY_KEY_VERIFICATION) == set(TIER_BACKEND_REGISTRY)
        assert {k for k, v in REGISTRY_KEY_VERIFICATION.items() if v} == {"ascend"}
        assert len(TIER_BACKEND_REGISTRY) == 4


class TestBoundary:
    def test_存根里没有实现里不存在的东西(self):
        for name in _stub_functions():
            assert name in MODULE_FUNCTIONS, f"存根里的 {name} 在实现里不存在"
        for name in _class_functions("KvCandidateLedger"):
            assert hasattr(KvCandidateLedger, name), f"存根里的 KvCandidateLedger.{name} 不存在"
        for name in _class_functions("TieredPool"):
            if name in _properties_of("TieredPool"):
                continue
            assert hasattr(TieredPool, name), f"存根里的 TieredPool.{name} 不存在"
        for name in _class_functions("BudgetArbiter"):
            if name in _properties_of("BudgetArbiter"):
                assert isinstance(getattr(BudgetArbiter, name), property)
                continue
            assert hasattr(BudgetArbiter, name), f"存根里的 BudgetArbiter.{name} 不存在"
        for name in _class_functions("FragmentationController"):
            if name in _properties_of("FragmentationController"):
                assert isinstance(getattr(FragmentationController, name), property)
                continue
            assert hasattr(
                FragmentationController, name
            ), f"存根里的 FragmentationController.{name} 不存在"
        for name, record in BUDGET_RECORDS:
            assert hasattr(record, "__dataclass_fields__"), f"存根里的 {name} 在实现里不是数据类"
        for name, record in FRAGMENTATION_RECORDS:
            assert hasattr(record, "__dataclass_fields__"), f"存根里的 {name} 在实现里不是数据类"

    def test_仅关键字参数如实标在存根里(self):
        """装配入口与管理器那句话同一口径：进池/管理器的可选参数刻意全是仅关键字。"""
        for operation in ("create_tiered_pool", "close"):
            node = (
                _stub_functions()[operation]
                if operation == "create_tiered_pool"
                else _class_functions("TieredPool")[operation]
            )
            shape, _ = _shape_from_stub(node)
            kinds = [kind for name, kind, _ in shape if name not in ("self", "backend")]
            assert "KEYWORD_ONLY" in kinds, f"{operation} 应有仅关键字参数"
            tail = set(kinds[kinds.index("KEYWORD_ONLY"):])
            assert tail <= {"KEYWORD_ONLY", "VAR_KEYWORD"} and "KEYWORD_ONLY" in tail, (
                f"{operation} 的可选参数应全是仅关键字（末尾可带 **kwargs），实际 {kinds}"
            )

    def test_装配入口的池侧参数是可选的_级二容量必须给(self):
        shape, _ = _shape_from_stub(_stub_functions()["create_tiered_pool"])
        by_name = {name: (kind, has_default) for name, kind, has_default in shape}
        assert by_name["backend"] == ("POSITIONAL_OR_KEYWORD", False)
        assert by_name["level2_capacity_bytes"] == ("KEYWORD_ONLY", False)
        for optional in (
            "device_index",
            "form",
            "workload",
            "base_allocator",
            "tier_spec",
            "policy",
            "transfer_stream",
            "tier_backend",
            "budget_policy",
            "compact_policy",
            "reclaim_pressure",
        ):
            assert by_name[optional] == ("KEYWORD_ONLY", True), optional
        assert by_name["pool_kwargs"][0] == "VAR_KEYWORD"

    @pytest.mark.parametrize("operation", ARBITER_OPERATIONS)
    def test_预算仲裁器方法的形参形状与实现一致(self, operation: str):
        stub_node = _class_functions("BudgetArbiter")[operation]
        stub_shape, stub_has_return = _shape_from_stub(stub_node)
        impl_attr = getattr(BudgetArbiter, operation)
        if operation == "policy":
            assert isinstance(impl_attr, property), "BudgetArbiter.policy 在实现里不是只读属性"
            return
        impl_shape, impl_has_return = _shape_from_impl(impl_attr)
        assert stub_shape == impl_shape, (
            f"BudgetArbiter.{operation} 的形参与存根不一致：\n"
            f"  存根 {stub_shape}\n  实现 {impl_shape}"
        )
        assert stub_has_return is impl_has_return is True

    @pytest.mark.parametrize("name,record", BUDGET_RECORDS)
    def test_预算仲裁面数据类的字段与存根一致(self, name: str, record):
        assert _stub_class_fields(name) == set(record.__dataclass_fields__), name

    def test_预算水位三区在存根里登记了(self):
        assert _stub_class_fields("BudgetZone") == {"OBSERVE", "LIMIT", "RECLAIM"}
        assert {z.name for z in BudgetZone} == {"OBSERVE", "LIMIT", "RECLAIM"}

    @pytest.mark.parametrize("operation", CONTROLLER_OPERATIONS)
    def test_碎片整理控制器方法的形参形状与实现一致(self, operation: str):
        stub_node = _class_functions("FragmentationController")[operation]
        stub_shape, stub_has_return = _shape_from_stub(stub_node)
        impl_attr = getattr(FragmentationController, operation)
        if operation == "policy":
            assert isinstance(
                impl_attr, property
            ), "FragmentationController.policy 在实现里不是只读属性"
            return
        impl_shape, impl_has_return = _shape_from_impl(impl_attr)
        assert stub_shape == impl_shape, (
            f"FragmentationController.{operation} 的形参与存根不一致：\n"
            f"  存根 {stub_shape}\n  实现 {impl_shape}"
        )
        assert stub_has_return is impl_has_return is True

    @pytest.mark.parametrize("name,record", FRAGMENTATION_RECORDS)
    def test_碎片整理面数据类的字段与存根一致(self, name: str, record):
        assert _stub_class_fields(name) == set(record.__dataclass_fields__), name


class TestError:
    def test_存根是合法的python语法(self):
        _stub_tree()

    def test_存根里没有实现体(self):
        def _assert_body_empty(name: str, node: ast.FunctionDef):
            statements = [s for s in node.body if not isinstance(s, (ast.Expr, ast.Pass))]
            assert not statements, f"存根里的 {name} 带了实现体"

        for name, node in _stub_functions().items():
            _assert_body_empty(name, node)
        for class_name in ("KvCandidateLedger", "TieredPool", "FragmentationController"):
            for name, node in _class_functions(class_name).items():
                _assert_body_empty(f"{class_name}.{name}", node)
