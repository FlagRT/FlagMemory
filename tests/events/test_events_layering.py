"""叶子包结构纪律：只依赖标准库、不依赖 `flagmemory` 其他子包、无弱引用、无并发设施、无芯片名。

这几条不是行为用例能证明的（行为用例只覆盖走过的那条路），所以用 ast 静态扫本包源码，
与 `tools/check_layering.py` 同一套做法；刻意不碰那个禁区脚本（本单一行都不许动它），
也不改 `tools/check_layering.py` 的受检包名单——独立测试先钉住，纳入门禁是另一批的事。
"""

from __future__ import annotations

import ast
import re
import threading
from pathlib import Path

import pytest

from flagmemory.events import Event, EventBus, EventKind, THREADING_CONTRACT, bus as bus_module

EVENTS_DIR = Path(__file__).resolve().parent.parent.parent / "flagmemory" / "events"

#: 本包允许依赖的标准库模块（白名单）。多一个都要先想清楚是不是真的需要它。
STDLIB_WHITELIST = frozenset(
    {"__future__", "collections", "dataclasses", "enum", "time", "types", "typing"}
)

#: 并发／弱引用／IO 类设施：本包一律不许用（单线程契约；池侧不变量 I-3 同口径）。
FORBIDDEN_MODULES = frozenset(
    {
        "weakref",
        "threading",
        "_thread",
        "multiprocessing",
        "concurrent",
        "subprocess",
        "queue",
        "asyncio",
        "socket",
        "signal",
        "contextvars",
        "importlib",
    }
)

#: 包内允许的相对依赖目标（只许指向本包兄弟模块，不许往上跳）。
ALLOWED_RELATIVE = frozenset({"bus", "types"})

#: 芯片字样（与 tests/assembly/ 的结构测试同一口径；本包一个都不许出现）。
BANNED_CHIP_WORDS = (
    "910",
    "ascend",
    "Ascend",
    "kunlun",
    "Kunlun",
    "mlu",
    "MLU",
    "ppu",
    "PPU",
    "cuda",
    "CUDA",
    "cann",
    "CANN",
    "npu",
    "NPU",
    "AscendC",
)
BANNED_CHIP_WORDS_CN = ("昇腾", "寒武纪", "昆仑芯", "平头哥")

DYNAMIC_IMPORT_CALLS = frozenset({"__import__", "import_module"})


def _event_files() -> list[Path]:
    files = sorted(EVENTS_DIR.glob("*.py"))
    assert len(files) >= 3, f"{EVENTS_DIR} 下应至少有 __init__.py / types.py / bus.py，实得 {files}"
    return files


def _tree(path: Path) -> ast.AST:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _import_entries(tree: ast.AST) -> list[tuple[int, int, str, str]]:
    """(行号, 相对层级, 模块名, 语句原文) 清单；绝对 import 的层级记 0。"""
    out: list[tuple[int, int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append((node.lineno, 0, alias.name, ast.unparse(node)))
        elif isinstance(node, ast.ImportFrom):
            out.append((node.lineno, node.level, node.module or "", ast.unparse(node)))
    return out


# ======================================================================
# 叶子包：只依赖标准库、不依赖 flagmemory 其他子包
# ======================================================================


class TestLeafPackage:
    def test_只依赖标准库白名单(self):
        offenders: list[str] = []
        for path in _event_files():
            for lineno, level, module, stmt in _import_entries(_tree(path)):
                if level != 0:
                    continue
                root = module.split(".")[0]
                if root not in STDLIB_WHITELIST:
                    offenders.append(f"{path.name}:{lineno} `{stmt}`")
        assert offenders == [], f"本包只许依赖标准库白名单，越界项：{offenders}"

    def test_不依赖flagmemory其他子包(self):
        offenders: list[str] = []
        for path in _event_files():
            for lineno, level, module, stmt in _import_entries(_tree(path)):
                if level == 0 and module.split(".")[0] == "flagmemory":
                    offenders.append(f"{path.name}:{lineno} `{stmt}`")
        assert offenders == [], f"叶子包不许依赖 flagmemory 其他子包（成环）：{offenders}"

    def test_相对依赖只在本包内_不许往上跳(self):
        offenders: list[str] = []
        for path in _event_files():
            for lineno, level, module, stmt in _import_entries(_tree(path)):
                if level == 0:
                    continue
                if level != 1 or module not in ALLOWED_RELATIVE:
                    offenders.append(f"{path.name}:{lineno} `{stmt}`")
        assert offenders == [], f"相对依赖越出本包：{offenders}"

    def test_没有动态import(self):
        offenders: list[str] = []
        for path in _event_files():
            tree = _tree(path)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = (
                    func.id
                    if isinstance(func, ast.Name)
                    else func.attr if isinstance(func, ast.Attribute) else ""
                )
                if name in DYNAMIC_IMPORT_CALLS:
                    offenders.append(f"{path.name}:{node.lineno} {name}(...)")
        assert offenders == [], f"不许用动态 import 把依赖藏起来：{offenders}"

    def test_包里的import行肉眼可见都是标准库(self):
        """对应验收判据「grep -rn 'import' 只见标准库」：逐行看被 grep 命中的行。

        这条同时钉住一件事：包内 docstring 与注释里不出现 import 字样，免得 grep 的
        结果里混进说明文字、看起来像依赖。
        """
        pattern = re.compile(
            r"^\s*(?:from\s+([A-Za-z_.][\w.]*)\s+import\b|import\s+([A-Za-z_][\w.]*))"
        )
        hits = 0
        for path in _event_files():
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if "import" not in line:
                    continue
                match = pattern.match(line)
                assert match, f"{path.name}:{lineno} 有 import 字样但不是语句：{line.strip()}"
                hits += 1
                module = match.group(1) or match.group(2)
                if module.startswith("."):
                    assert module.lstrip(".") in ALLOWED_RELATIVE, (
                        f"{path.name}:{lineno} 相对依赖越出本包：{line.strip()}"
                    )
                else:
                    assert module.split(".")[0] in STDLIB_WHITELIST, (
                        f"{path.name}:{lineno} 依赖白名单外的模块：{line.strip()}"
                    )
        assert hits >= 6, f"grep 'import' 只命中 {hits} 行，多半是扫描路径写错了"


# ======================================================================
# 断言 7：单线程契约——不启线程、不引入并发设施；契约可由测试读出
# ======================================================================


class TestSingleThreadContract:
    def test_不使用并发与弱引用设施(self):
        offenders: list[str] = []
        for path in _event_files():
            for lineno, level, module, stmt in _import_entries(_tree(path)):
                root = module.split(".")[0]
                if root in FORBIDDEN_MODULES:
                    offenders.append(f"{path.name}:{lineno} `{stmt}`")
        assert offenders == [], f"本包不许引并发／弱引用设施：{offenders}"

    def test_包源码里出现不了weakref字样(self):
        for path in _event_files():
            source = path.read_text(encoding="utf-8")
            assert "weakref" not in source, f"{path.name} 出现了 weakref（I-3 同口径：禁弱引用）"

    def test_单线程契约写进docstring且可由常数读出(self):
        assert isinstance(THREADING_CONTRACT, str) and THREADING_CONTRACT
        assert bus_module.THREADING_CONTRACT == THREADING_CONTRACT
        assert THREADING_CONTRACT in (bus_module.__doc__ or ""), "契约原文必须在模块 docstring 里"
        for word in ("单线程", "不启线程", "不加锁"):
            assert word in THREADING_CONTRACT, f"契约文字缺「{word}」"

    def test_发布不新增线程(self):
        """行为侧再钉一次：发布（含回调）不启任何线程。"""
        bus = EventBus(enabled=True)
        bus.subscribe(lambda e: None)
        before = threading.active_count()
        for _ in range(50):
            bus.publish(Event(kind=EventKind.RELEASED, source="pool", object_id=1))
        assert threading.active_count() == before


# ======================================================================
# 芯片名不得出现
# ======================================================================


class TestNoChipNames:
    def test_本包源码不出现芯片字样(self):
        offenders: list[str] = []
        for path in _event_files():
            source = path.read_text(encoding="utf-8")
            for word in BANNED_CHIP_WORDS:
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(word)}(?![A-Za-z0-9])", source):
                    offenders.append(f"{path.name} 出现 {word!r}")
            for word in BANNED_CHIP_WORDS_CN:
                if word in source:
                    offenders.append(f"{path.name} 出现 {word!r}")
        assert offenders == [], f"本包出现芯片字样：{offenders}"


# ======================================================================
# 不给空壳
# ======================================================================


class TestNoShells:
    def test_没有空壳函数(self):
        """没有只有文档字符串、只有 pass、或只抛 NotImplementedError 的函数／方法。"""
        offenders: list[str] = []
        for path in _event_files():
            tree = _tree(path)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                body = [
                    stmt
                    for stmt in node.body
                    if not (
                        isinstance(stmt, ast.Expr)
                        and isinstance(stmt.value, ast.Constant)
                        and isinstance(stmt.value.value, str)
                    )
                ]
                if not body:
                    offenders.append(f"{path.name}:{node.lineno} {node.name} 只有文档字符串")
                    continue
                for stmt in body:
                    if isinstance(stmt, ast.Pass):
                        offenders.append(f"{path.name}:{node.lineno} {node.name} 只有 pass")
                    if (
                        isinstance(stmt, ast.Raise)
                        and isinstance(stmt.exc, ast.Call)
                        and getattr(stmt.exc.func, "id", "") == "NotImplementedError"
                    ):
                        offenders.append(f"{path.name}:{node.lineno} {node.name} 抛 NotImplementedError")
        assert offenders == [], f"本包不许有壳：{offenders}"

    def test_顶层导出的名字都是真对象(self):
        import flagmemory.events as events

        for name in events.__all__:
            assert hasattr(events, name), f"__all__ 里列了 {name} 但导出不到"
        assert events.__all__ == sorted(events.__all__)
        with pytest.raises(AttributeError):
            getattr(events, "NoSuchThing")
