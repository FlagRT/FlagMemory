"""碎片整理（装配层入口）：触发判据、分档执行与如实报告。

本模块把池的接口 9「碎片视图」（`query_fragmentation`）与接口 10「整理」（`compact`）
接成装配层的独立入口，对外的三件是 `FragmentationPolicy` / `FragmentationController` /
`CompactionReport`（另加只读快照 `FragmentationReport` 与装配用的
`create_fragmentation_controller`）：

- **整理本体一律复用池的 `compact()`**（把 `可复用` 块交回底座），本模块不另造整理动作、
  不改池语义；控制器的取数只经池的对外口（`query_fragmentation` / `compact` /
  `query_audit` / `tier_table`），不碰私有账本。
- **触发以独立入口为主**：调用方显式调 `FragmentationController.compact()`。压力时要不要
  顺带整理由调用方决定，**不写死进预算仲裁**（`assembly/budget.py` 的 `arbitrate()` 不
  调用本模块）；本模块也不 import 预算仲裁。
- **「起作用」的判据**不看 `engine_fragmentation`（口径是「可复用 ÷ 持有」，**不是碎片
  率**）也不看 `largest_servable_bytes`（整理只删空闲表，该数只会持平或下降）。有效的
  可观测判据是：整理前后同一请求失败→成功、底座在管字节真实下降（由调用方 / 用例对
  底座侧计数）、在用与不可回收块不误伤、二次扫描幂等如实、可复跑。
- **本层整理动作只有「交回底座」一种**：不含相邻空闲块合并、不含在用块压缩迁移、不承诺
  `device_free` 下降（`I-9`：池不持有地址空间，合并做不到，这是现状而非待优化项）。

**保留水线**：`keep_reusable_bytes` = 整理后目标档至少保留多少可复用字节（防把复用命中
全清空）。池的 `compact` 只能按档整档交回、不能部分保留 ⇒ 保留水线按整档粒度执行：从
可复用字节最大的档开始整档交回，交回后会跌破水线的那一档整档保留（写进
`degradations`）。`min_pool_bytes` = 池持有字节低于门槛就不整理。

**不给空壳**：未声明整理策略时装配句柄 `.compactor is None`（整理未启用，如实可查）；
建独立控制器必须给 `FragmentationPolicy`。没有可交回的可复用块时如实返回「无改善」
（`I-10`：空操作不报成功）。`should_compact()` 只判不做，不报成功。

**长期归属**：池的 15 条对外接口面解冻时，判据 / 报告是否下沉到池内另行决定；对外入口
（`FragmentationPolicy` / `FragmentationController` / `create_fragmentation_controller`
与 `report` / `should_compact` / `compact` 三个方法）与返回结构不变，调用方不用改。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from ..pool import (
    AuditView,
    BlockPool,
    DegradationNotice,
    FragmentationView,
    InvalidArgument,
)

__all__ = [
    "FragmentationPolicy",
    "FragmentationReport",
    "CompactionReport",
    "FragmentationController",
    "create_fragmentation_controller",
]

#: 固定的限制说明：本层整理动作的边界与不许拿来做证据的两个数（原样进报告）。
_LIMITS = (
    "本层整理动作只有「可复用块交回底座」：不含相邻空闲块合并、不含在用块压缩迁移；"
    "不承诺 device_free 下降；整理后同档请求需重新向底座取块；"
    "engine_fragmentation（可复用 ÷ 持有，不是碎片率）与 largest_servable_bytes"
    "（整理后只会持平或下降）均不能用来说明整理起了作用。"
)

#: 固定的依据说明：触发入口语义与有效性判据（原样进报告）。
_BASIS = (
    "触发入口：显式调用（独立入口为主；压力时是否顺带由调用方决定，未写死进预算仲裁）。"
    "有效性判据：整理前后同一请求失败→成功、底座在管字节真实下降、在用与不可回收块不误伤、"
    "二次扫描幂等如实、可复跑 —— 不看 engine_fragmentation / largest_servable_bytes。"
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonneg_int(value: Any) -> bool:
    return _is_int(value) and value >= 0


def _exact_ratio(value: Any, name: str) -> Fraction:
    """把 0..1 的比率转成精确分数（边界比较不经浮点乘除）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidArgument(f"{name} 必须是 0..1 的数，收到 {value!r}")
    if not math.isfinite(value):
        raise InvalidArgument(f"{name} 必须是有限数，收到 {value!r}")
    ratio = Fraction(str(value))
    if not 0 <= ratio <= 1:
        raise InvalidArgument(f"{name} 必须在 0..1 之间，收到 {value!r}")
    return ratio


@dataclass(frozen=True)
class FragmentationPolicy:
    """整理策略与配置面（唯一手写入口）：目标档 / 是否允许交回 / 保留水线 / 池门槛 / 水位参考。

    - `target_tiers`：要整理哪些档（字节数）；`None` = 池档位表里的全档。每个值必须是正整数，
      且在建控制器 / 装配时必须在池的档位表里（否则报 `InvalidArgument`）。
    - `allow_return_to_base`：是否允许把可复用块交回底座；`False` 时本层没有别的整理动作
      （无搬移、无合并），`compact()` 零动作并如实给出原因。
    - `keep_reusable_bytes`：整理后目标档至少保留多少可复用字节（非负 int；按整档粒度执行，
      见模块头「保留水线」）。
    - `min_pool_bytes`：池持有字节低于该门槛就不整理（非负 int；0 = 不设门槛）。
    - `trigger_min_engine_ratio`：可选水位参考（0..1）；给了且当前 `engine_fragmentation`
      （可复用 ÷ 持有，**不是碎片率**）低于它时 `should_compact()` 判暂不整理。它只是
      调用方给定的水位下限，**不单独作为「有没有碎片 / 整理好不好」的判据**。
    """

    target_tiers: tuple[int, ...] | None = None
    allow_return_to_base: bool = True
    keep_reusable_bytes: int = 0
    min_pool_bytes: int = 0
    trigger_min_engine_ratio: float | None = None

    def __post_init__(self) -> None:
        tiers = self.target_tiers
        if tiers is not None:
            if isinstance(tiers, (bool, int, str, bytes)):
                raise InvalidArgument(
                    f"target_tiers 必须是档位字节数的序列或 None，收到 {tiers!r}"
                )
            try:
                items = tuple(tiers)
            except TypeError as exc:
                raise InvalidArgument(
                    f"target_tiers 必须是档位字节数的序列或 None，收到 {tiers!r}"
                ) from exc
            for tier in items:
                if not _is_int(tier) or tier <= 0:
                    raise InvalidArgument(
                        f"target_tiers 里的档位必须是正 int，收到 {tier!r}"
                    )
            object.__setattr__(self, "target_tiers", tuple(sorted(set(items))))
        if not isinstance(self.allow_return_to_base, bool):
            raise InvalidArgument(
                f"allow_return_to_base 必须是 True / False，收到 {self.allow_return_to_base!r}"
            )
        if not _is_nonneg_int(self.keep_reusable_bytes):
            raise InvalidArgument(
                f"keep_reusable_bytes 必须是非负 int，收到 {self.keep_reusable_bytes!r}"
            )
        if not _is_nonneg_int(self.min_pool_bytes):
            raise InvalidArgument(
                f"min_pool_bytes 必须是非负 int，收到 {self.min_pool_bytes!r}"
            )
        if self.trigger_min_engine_ratio is not None:
            _exact_ratio(self.trigger_min_engine_ratio, "trigger_min_engine_ratio")


@dataclass(frozen=True)
class FragmentationReport:
    """碎片视图的只读报告（`FragmentationController.report()` 的产出）。

    - `view`：池的 `query_fragmentation()` 原文（双指标 + 各档空闲分布 + 最大可立刻满足
      的单块）。
    - `target_tiers`：本次策略要看的档位（显式 target_tiers 或池全档）。
    - `reusable_by_tier`：目标档的 `(可复用块数, 可复用字节)`（取自 `view.tiers`）。
    - `eligible_tiers` / `skipped_tiers`：按当前策略（是否允许交回、池门槛、保留水线）
      会被整档交回的档位 / 整档保留的档位（只算不做）。
    - `eligible_blocks` / `eligible_bytes`：会被交回的合计（只算不做）。
    - `limits`：固定的边界与陷阱说明（原样带出）。
    """

    policy: FragmentationPolicy
    view: FragmentationView
    target_tiers: tuple[int, ...]
    reusable_by_tier: dict[int, tuple[int, int]]
    eligible_tiers: tuple[int, ...]
    skipped_tiers: tuple[int, ...]
    eligible_blocks: int
    eligible_bytes: int
    keep_reusable_bytes: int
    limits: str


@dataclass(frozen=True)
class CompactionReport:
    """一次碎片整理的回报（`FragmentationController.compact()` 的产出，如实回报）。

    - `action`：`"return_to_base"`（确有交回）或 `"none"`（未动池：不允许交回 / 低于池
      门槛 / 没有可交回块 / 被保留水线拦住）。
    - `acted_tiers` / `skipped_tiers`：实际整档交回的档位 / 被保留水线整档留下的档位。
    - `before` / `after`：整理前后的池碎片视图原文；`audit_before` / `audit_after`：整理
      前后的池审计视图原文（对账用）。
    - `per_tier`：`档位字节数 → (交回块数, 交回字节数)`（只含实际交回的档）。
    - `returned_blocks` / `returned_bytes`：合计（与池 `CompactResult` 同口径）。
    - `kept_reusable_bytes`：整理后目标档仍可复用的字节（按 `after` 实测）。
    - `improved`：`returned_blocks > 0`（照池的 `I-10`：空操作不报成功）。
    - `note`：人话说明（无改善时明确写「无改善」）；`basis`：触发与有效性判据说明；
      `limits`：固定边界说明（含「不许拿 engine_fragmentation / largest_servable_bytes
      证明整理有效」）；`degradations`：生效中的降级（保留水线按整档粒度执行时一条）。
    """

    policy: FragmentationPolicy
    action: str
    target_tiers: tuple[int, ...]
    acted_tiers: tuple[int, ...]
    skipped_tiers: tuple[int, ...]
    before: FragmentationView
    after: FragmentationView
    audit_before: AuditView
    audit_after: AuditView
    per_tier: dict[int, tuple[int, int]]
    returned_blocks: int
    returned_bytes: int
    kept_reusable_bytes: int
    improved: bool
    note: str
    basis: str
    limits: str
    degradations: tuple[DegradationNotice, ...]


class FragmentationController:
    """碎片整理控制器：`report()` 只读 / `should_compact()` 只判不做 / `compact()` 执行。

    不要直接构造：经 `create_tiered_pool(..., compact_policy=...)` 装配（句柄 `.compactor`）
    或 `create_fragmentation_controller(pool, policy=...)` 独立使用。整理本体一律经池的
    `compact()` 执行，本类只做「选档 → 调池 → 汇总如实回报」。
    """

    def __init__(self, pool: BlockPool, *, policy: FragmentationPolicy) -> None:
        if not isinstance(pool, BlockPool):
            raise InvalidArgument(
                f"碎片整理控制器要一个池实例（create_pool / create_tiered_pool 的产出），收到 {pool!r}"
            )
        if not isinstance(policy, FragmentationPolicy):
            raise InvalidArgument(
                f"整理策略必须是 FragmentationPolicy，收到 {policy!r}；不给策略就不要装配控制器"
                "（装配句柄的 .compactor 为 None 即整理未启用，如实可查）。"
            )
        self._pool = pool
        self._policy = policy
        self._all_tiers = tuple(pool.tier_table.tiers)
        if policy.target_tiers is not None:
            unknown = [t for t in policy.target_tiers if t not in self._all_tiers]
            if unknown:
                raise InvalidArgument(
                    f"整理策略 target_tiers 里的档位 {unknown} 不在池的档位表里"
                    f"（共 {len(self._all_tiers)} 档）。"
                )

    @property
    def policy(self) -> FragmentationPolicy:
        """当前生效的整理策略。"""
        return self._policy

    # ------------------------------------------------------------------
    # 内部：选档（只算不动）
    # ------------------------------------------------------------------

    def _resolve_targets(self, tier_bytes: int | None) -> tuple[int, ...]:
        if tier_bytes is not None:
            if not _is_int(tier_bytes):
                raise InvalidArgument(
                    f"tier_bytes 必须是档位表里的整数或 None，收到 {tier_bytes!r}"
                )
            if tier_bytes not in self._all_tiers:
                raise InvalidArgument(
                    f"档位 {tier_bytes} 不在档位表里（共 {len(self._all_tiers)} 档）。"
                )
            return (tier_bytes,)
        if self._policy.target_tiers is not None:
            return self._policy.target_tiers
        return self._all_tiers

    def _select(
        self,
        view: FragmentationView,
        targets: tuple[int, ...],
        *,
        allow_return_to_base: bool,
    ) -> tuple[tuple[int, ...], tuple[int, ...], dict[int, tuple[int, int]], str | None]:
        """按策略算出会被整档交回的档位、被水线整档留下的档位，以及阻塞原因。"""
        free = {t.tier_bytes: t for t in view.tiers}
        reusable_by_tier = {
            tier: (free[tier].reusable_blocks, free[tier].reusable_bytes)
            for tier in targets
        }
        candidates = [t for t in targets if reusable_by_tier[t][1] > 0]
        if not allow_return_to_base:
            return (), tuple(sorted(candidates)), reusable_by_tier, "disabled"
        if view.watermark.pool_total < self._policy.min_pool_bytes:
            return (), tuple(sorted(candidates)), reusable_by_tier, "min_pool"
        if not candidates:
            return (), (), reusable_by_tier, "empty"
        keep = self._policy.keep_reusable_bytes
        remaining = sum(reusable_by_tier[t][1] for t in candidates)
        eligible: list[int] = []
        skipped: list[int] = []
        for tier in sorted(candidates, key=lambda t: (-reusable_by_tier[t][1], t)):
            nbytes = reusable_by_tier[tier][1]
            if remaining - nbytes >= keep:
                eligible.append(tier)
                remaining -= nbytes
            else:
                skipped.append(tier)
        eligible.sort()
        skipped.sort()
        return tuple(eligible), tuple(skipped), reusable_by_tier, (None if eligible else "keep_line")

    # ------------------------------------------------------------------
    # 只读报告
    # ------------------------------------------------------------------

    def report(self) -> FragmentationReport:
        """只读碎片报告：池碎片视图原文 + 目标档可复用分布 + 会被交回的档位（只算不做）。"""
        view = self._pool.query_fragmentation()
        targets = self._resolve_targets(None)
        eligible, skipped, reusable_by_tier, _ = self._select(
            view, targets, allow_return_to_base=self._policy.allow_return_to_base
        )
        return FragmentationReport(
            policy=self._policy,
            view=view,
            target_tiers=targets,
            reusable_by_tier=reusable_by_tier,
            eligible_tiers=eligible,
            skipped_tiers=skipped,
            eligible_blocks=sum(reusable_by_tier[t][0] for t in eligible),
            eligible_bytes=sum(reusable_by_tier[t][1] for t in eligible),
            keep_reusable_bytes=self._policy.keep_reusable_bytes,
            limits=_LIMITS,
        )

    # ------------------------------------------------------------------
    # 判据（只判不做）
    # ------------------------------------------------------------------

    def should_compact(self) -> tuple[bool, str]:
        """只判不做：当前是否值得调一次 `compact()`，并给人话原因（未命中明说，不报成功）。

        判据主体：有可交回的可复用块、且交回后仍高于 `keep_reusable_bytes` 保留水线、且
        池持有字节不低于 `min_pool_bytes`。空池 / 没有可复用块 / 低于水线 / 不允许交回
        一律返回 `False` + 原因（`I-10`：空操作不报成功）；`engine_fragmentation == 0`
        只说明分母为 0 或没有可复用块，**不是**「没有碎片、已整理好」的结论。
        调用方给了 `trigger_min_engine_ratio` 时它只作水位下限参考（口径是可复用 ÷ 持有，
        不是碎片率），不参与「整理是否有效」的判定。本方法不改池状态。
        """
        view = self._pool.query_fragmentation()
        targets = self._resolve_targets(None)
        pool_total = view.watermark.pool_total
        total_reusable = sum(
            t.reusable_bytes for t in view.tiers if t.tier_bytes in targets
        )
        if pool_total == 0:
            return (
                False,
                "池为空（持有 0 字节）：没有可整理的可复用块；不把空操作当成「已整理好」的"
                "成功（I-10）。engine_fragmentation==0 只是「可复用 ÷ 持有」分母为 0 的读数，"
                "不是「无碎片」的结论。",
            )
        if not self._policy.allow_return_to_base:
            return (
                False,
                "策略不允许交回底座：本层没有别的整理动作 —— 无搬移、无合并（池不持有地址"
                "空间，I-9）；不整理，不报成功。",
            )
        if pool_total < self._policy.min_pool_bytes:
            return (
                False,
                f"池持有 {pool_total} 字节低于门槛 min_pool_bytes={self._policy.min_pool_bytes}："
                "不整理，不报成功。",
            )
        eligible, _skipped, reusable_by_tier, _reason = self._select(
            view, targets, allow_return_to_base=True
        )
        if not eligible:
            if total_reusable == 0:
                return (
                    False,
                    "目标档没有可复用块（无闲置可交回）：无改善，不整理（I-10：空操作不报成功）。",
                )
            return (
                False,
                f"目标档可复用 {total_reusable} 字节：交回任一整档后都会跌破保留水线 "
                f"keep_reusable_bytes={self._policy.keep_reusable_bytes}（整理会把复用命中清掉），"
                "不整理。",
            )
        if self._policy.trigger_min_engine_ratio is not None:
            threshold = float(self._policy.trigger_min_engine_ratio)
            if view.engine_fragmentation < threshold:
                return (
                    False,
                    f"水位参考未达：engine_fragmentation={view.engine_fragmentation:.6f} < "
                    f"trigger_min_engine_ratio={threshold}（该数口径是「可复用 ÷ 持有」，"
                    "仅作调用方给定的水位参考，不是碎片率）。",
                )
        blocks = sum(reusable_by_tier[t][0] for t in eligible)
        nbytes = sum(reusable_by_tier[t][1] for t in eligible)
        return (
            True,
            f"可整理：按整档交回底座 {blocks} 块 / {nbytes} 字节（档位 {list(eligible)}），"
            f"保留可复用不少于 keep_reusable_bytes={self._policy.keep_reusable_bytes}。"
            "整理动作只有「交回底座」，不含合并/迁移；是否起作用不看 engine_fragmentation / "
            "largest_servable_bytes。",
        )

    # ------------------------------------------------------------------
    # 执行（复用池的 compact，逐档一次）
    # ------------------------------------------------------------------

    def compact(
        self,
        *,
        tier_bytes: int | None = None,
        allow_return_to_base: bool | None = None,
    ) -> CompactionReport:
        """执行整理：按策略选档 → 逐档调池的 `compact(tier_bytes=档)` → 汇总如实回报。

        - `tier_bytes`：显式指定只整理某一档（`None` = 用策略的 `target_tiers`，再缺省全档）。
          不在池档位表里 ⇒ 报 `InvalidArgument`（沿用池的报错语义，不吞）。
        - `allow_return_to_base`：覆盖策略里的开关（`None` = 用策略）。`False` 时零动作：
          不调池、`action == "none"`、原因写明「无搬移、无合并」。
        - 没有可交回的可复用块 / 低于池门槛 / 被保留水线拦住 ⇒ 不调池、`action == "none"`、
          `improved is False`、note 含「无改善」（`I-10`：空操作不报成功）。
        - 每次调池都带 `allow_return_to_base=True`（是否交回由本层先把关）；池抛出的异常
          原样上抛，不吞、不改写。
        """
        if allow_return_to_base is not None and not isinstance(allow_return_to_base, bool):
            raise InvalidArgument(
                f"allow_return_to_base 只能是 True / False / None，收到 {allow_return_to_base!r}"
            )
        targets = self._resolve_targets(tier_bytes)
        allow = (
            self._policy.allow_return_to_base
            if allow_return_to_base is None
            else allow_return_to_base
        )

        before = self._pool.query_fragmentation()
        audit_before = self._pool.query_audit()
        eligible, skipped, reusable_by_tier, reason = self._select(
            before, targets, allow_return_to_base=allow
        )

        per_tier: dict[int, tuple[int, int]] = {}
        returned_blocks = 0
        returned_bytes = 0
        for tier in eligible:
            result = self._pool.compact(tier_bytes=tier, allow_return_to_base=True)
            per_tier[tier] = (result.returned_blocks, result.returned_bytes)
            returned_blocks += result.returned_blocks
            returned_bytes += result.returned_bytes

        after = self._pool.query_fragmentation()
        audit_after = self._pool.query_audit()
        improved = returned_blocks > 0
        action = "return_to_base" if improved else "none"
        kept_reusable = sum(t.reusable_bytes for t in after.tiers if t.tier_bytes in targets)

        degradations: list[DegradationNotice] = []
        if improved and skipped and self._policy.keep_reusable_bytes > 0:
            kept_bytes = sum(reusable_by_tier[t][1] for t in skipped)
            degradations.append(
                DegradationNotice(
                    key="keep_line_per_tier_granularity",
                    action=(
                        "保留水线按整档粒度执行：池的 compact 只能整档交回、不能部分保留；"
                        f"档位 {list(skipped)} 整档保留（可复用 {kept_bytes} 字节）"
                    ),
                    cost="可交回字节可能少于按水线精确计算的量（宁可多留，不把复用命中清空）",
                )
            )

        if improved:
            note = (
                f"按档交回底座 {returned_blocks} 块 / {returned_bytes} 字节"
                f"（档位 {list(eligible)}）；目标档保留可复用 {kept_reusable} 字节"
                f"（水线 keep_reusable_bytes={self._policy.keep_reusable_bytes}）。"
                "本层的整理动作只有「交回底座」。"
            )
        elif reason == "disabled":
            note = (
                "不允许交回底座：本层无可做的整理动作 —— 无搬移、无合并（池不持有地址空间，"
                "I-9）；无改善（I-10：空操作不报成功）。"
            )
        elif reason == "min_pool":
            note = (
                f"池持有 {before.watermark.pool_total} 字节低于门槛 "
                f"min_pool_bytes={self._policy.min_pool_bytes}：不整理，无改善。"
            )
        elif reason == "empty":
            note = "目标档没有可交回的可复用块，无改善（I-10：不把空操作报成成功）。"
        else:
            note = (
                "目标档可复用字节未超过保留水线 "
                f"keep_reusable_bytes={self._policy.keep_reusable_bytes}：无可交回档位，无改善。"
            )

        return CompactionReport(
            policy=self._policy,
            action=action,
            target_tiers=targets,
            acted_tiers=eligible,
            skipped_tiers=skipped,
            before=before,
            after=after,
            audit_before=audit_before,
            audit_after=audit_after,
            per_tier=per_tier,
            returned_blocks=returned_blocks,
            returned_bytes=returned_bytes,
            kept_reusable_bytes=kept_reusable,
            improved=improved,
            note=note,
            basis=_BASIS,
            limits=_LIMITS,
            degradations=tuple(degradations),
        )


def create_fragmentation_controller(
    pool: BlockPool, *, policy: FragmentationPolicy
) -> FragmentationController:
    """建一个独立的碎片整理控制器（只建池也行）：`report` / `should_compact` / `compact`。

    独立用法不依赖分层存储与预算仲裁：整理经池自己的 `compact()` 执行。未声明策略就不建
    —— 不给空壳：`policy` 必须是 `FragmentationPolicy`。
    """
    return FragmentationController(pool, policy=policy)
