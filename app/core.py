"""核心算法与通信协议（NumPy + 标准库 struct，无第三方依赖）。

设计要点
--------
1. 数据：64 维传感器标定样本；两个 worker 各持 ``N_PER_WORKER``（等量）条样本，
   固定随机种子可复现。两端激励尺度不同（模拟两张卡/两个标定工位的增益与工况差异），
   因此第 0 轮在零权重处的完整梯度范数量级明显不同（实测约 10 倍以上）。

2. 协议：梯度交换使用小端紧凑二进制帧，正文长度完全确定，便于把
   “查询正文 + 回报正文”逐字节计入限额。协调端与卡片端共用同一套编解码，
   不存在 JSON 浮点文本长度不确定的问题。

3. 全局 Top-K：每端只回报本端候选 ``c = g + r`` 的本地 Top-m
   （``m = min(K, 64)``）。全局 Top-K 必包含在各端本地 Top-K 的并集中
   （任一进入全局前 K 的端内条目，其端内排名不可能超过 K），因此合并两端
   候选后排序取前 K 与“拿到两端全部 128 个坐标再排序”严格等价；
   排序键为 ``(-|value|, worker_id, dim)``，同值按进程号、维号升序。

4. 残量：每个 worker 维护 ``r``。每轮候选 ``c = g(w) + r``；
   全局入选的 (worker, dim) 其整份候选值被发送，该分量残量清零；
   未入选分量的候选值原样留作下一轮残量（``r'[j] = c[j]``）。
   入选反馈（ack 维表）搭在下一轮梯度查询帧里带回，使失败轮次不产生
   任何残量变更：失败轮的查询/回报处理是纯计算，残量只在对“已提交轮次”
   的 ack 应用时推进，且应用是按轮次幂等的绝对值赋值。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

DIMS = 64                  # 64 维传感器样例
N_PER_WORKER = 256         # 每个独立进程持有的等量样本数
WORKER_COUNT = 2
K_MAX = WORKER_COUNT * DIMS  # 全局坐标总数 128，K 的合法上界
LR_DEFAULT = 0.02           # 全局参数更新学习率（协调端持有）

# 两端激励尺度：刻意拉开首轮梯度量级（card0 高增益/强激励，card1 低增益/弱激励）
WORKER_SCALES: tuple[float, float] = (2.2, 0.55)
WORKER_SEEDS: tuple[int, int] = (202412040, 202412041)
TRUE_WEIGHT_SEED = 20241204

ACK_NONE = 0xFFFFFFFF      # 查询帧中 ack_round 的“无确认”哨兵


class StaleQueryError(Exception):
    """落后/失效查询拒绝：轮号落后于卡端最新轮号，或训练代号（epoch）不匹配。

    ``kind``：
    - ``stale_epoch``：查询来自上一代训练（reset 之后的旧查询，即使轮号更大也拒绝）；
    - ``stale_round``：查询轮号落后于本端已处理的最新轮号。
    拒绝时卡端状态（残量、待确认候选、最新轮号）一律不变。
    """

    def __init__(self, kind: str, *, round_id: int, latest_round: int,
                 epoch: int, latest_epoch: int) -> None:
        self.kind = kind
        self.round_id = int(round_id)
        self.latest_round = int(latest_round)
        self.epoch = int(epoch)
        self.latest_epoch = int(latest_epoch)
        super().__init__(
            f"{kind}: query(epoch={epoch}, round={round_id}) 被拒绝，"
            f"卡端当前 epoch={latest_epoch}, latest_round={latest_round}"
        )

MAGIC_QUERY = b"GCQ1"       # gradient query 帧
MAGIC_REPORT = b"GCR1"      # gradient report 帧

# 查询帧固定头: magic(4s) round_id(I) ack_round(I) k(H) dims(H) ack_count(H)
# 小端、无填充 => 18 字节；其后跟 dims 个 f64 权重，再跟 ack_count 个 u16 维号。
QUERY_HEADER = struct.Struct("<4sIIHHH")
QUERY_WEIGHT_FMT = "<%dd"  # 仅用于尺寸说明；实际用 ndarray.tobytes 写小端 f8
U16 = struct.Struct("<H")
F64 = struct.Struct("<d")

# 回报帧固定头: magic(4s) round_id(I) worker_id(B) item_count(H) loss(d)
# => 4+4+1+2+8 = 19 字节；其后每个条目为 dim(u16) + value(f64) = 10 字节。
REPORT_HEADER = struct.Struct("<4sIBHd")
REPORT_ITEM = struct.Struct("<Hd")


# ---------------------------------------------------------------------------
# 数据与梯度
# ---------------------------------------------------------------------------

def make_true_weights(dims: int = DIMS, seed: int = TRUE_WEIGHT_SEED) -> np.ndarray:
    """生成确定性的“真实标定系数”（少数通道较强，便于 Top-K 有明显目标）。"""
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 1.0, size=dims)
    w[::16] *= 2.0  # 第 0,16,32,48 通道标定系数更强
    return w.astype(np.float64)


def make_shard(
    worker_id: int,
    dims: int = DIMS,
    n: int = N_PER_WORKER,
    true_w: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """生成某一端进程持有的线性回归样本 ``(X, y)``，形状 ``(n, dims)`` / ``(n,)``。

    两端样本数严格相等；随机种子按进程号区分，整体可复现。
    """
    if worker_id not in (0, 1):
        raise ValueError(f"worker_id 必须是 0 或 1，收到 {worker_id!r}")
    if true_w is None:
        true_w = make_true_weights(dims)
    scale = WORKER_SCALES[worker_id]
    rng = np.random.default_rng(WORKER_SEEDS[worker_id])
    x = rng.normal(0.0, 1.0, size=(n, dims)).astype(np.float64) * scale
    noise = rng.normal(0.0, 0.15 * scale, size=n).astype(np.float64)
    y = x @ true_w + noise
    return x, y


def linear_grad_and_loss(
    x: np.ndarray, y: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, float]:
    """均值平方损失 ``L = 1/(2n) ||Xw-y||^2`` 及其梯度 ``X^T(Xw-y)/n``。

    两端 n 相等，因此协调端按 1/2 平均两个端的稀疏梯度，恰好等于合并样本的
    等权均值梯度的稀疏近似。
    """
    w = np.asarray(w, dtype=np.float64)
    residual = x @ w - y
    n = x.shape[0]
    loss = float(0.5 * np.mean(residual * residual))
    grad = (x.T @ residual) / n
    return grad.astype(np.float64, copy=False), loss


# ---------------------------------------------------------------------------
# 字节尺寸（与编解码严格一致，用于配额预检与实测对账）
# ---------------------------------------------------------------------------

def query_size(dims: int, ack_count: int) -> int:
    """查询正文精确字节数：固定头 + dims*8 权重 + ack_count*2 维号。"""
    return QUERY_HEADER.size + 8 * dims + 2 * ack_count


def report_size(item_count: int) -> int:
    """回报正文精确字节数：固定头 + item_count*10 个 (dim,value)。"""
    return REPORT_HEADER.size + REPORT_ITEM.size * item_count


def local_item_count(k: int, dims: int = DIMS) -> int:
    """每端回报的候选条目数：本地 Top-m，``m = min(K, dims)``。"""
    return max(0, min(int(k), int(dims)))


def round_byte_estimate(k: int, dims: int = DIMS, last_ack_counts: Sequence[int] | None = None) -> dict:
    """给出一轮梯度交换的精确字节预算与“传输两端完整梯度”的对照基线。

    ``last_ack_counts`` 为上一已提交轮次中每端被全局选中的维数
    （首轮为 ``[0, 0]``）。ack 维表搭在下一轮查询帧中。
    """
    k = int(k)
    m = local_item_count(k, dims)
    if last_ack_counts is None:
        ack0 = ack1 = 0
    else:
        ack0, ack1 = (int(last_ack_counts[0]), int(last_ack_counts[1]))
    q0 = query_size(dims, ack0)
    q1 = query_size(dims, ack1)
    r0 = report_size(m)
    r1 = report_size(m)
    sparse_round = q0 + q1 + r0 + r1

    full_report_each = report_size(dims)          # 一端回传完整 64 维梯度
    full_gradient_both = 2 * full_report_each     # 两端完整梯度回报正文
    full_exchange_first = 2 * query_size(dims, 0) + full_gradient_both
    # 稳态（ack 总数恒等于 K：每个入选条目恰属于一端）查询总量
    steady_queries = 2 * QUERY_HEADER.size + 8 * dims * 2 + 2 * k
    sparse_round_steady = steady_queries + 2 * report_size(m)
    cap_recommended = sparse_round_steady + 64
    return {
        "k": k,
        "dims": dims,
        "local_items_per_worker": m,
        "query_bytes_worker0": q0,
        "query_bytes_worker1": q1,
        "report_bytes_worker0": r0,
        "report_bytes_worker1": r1,
        "sparse_round_bytes_planned": sparse_round,
        "sparse_round_bytes_steady": sparse_round_steady,
        "full_gradient_report_bytes_each": full_report_each,
        "full_gradient_report_bytes_both": full_gradient_both,
        "full_exchange_bytes_first": full_exchange_first,
        "cap_recommended": cap_recommended,
        "cap_below_full_gradient_both": cap_recommended < full_gradient_both,
    }


# ---------------------------------------------------------------------------
# 二进制编解码
# ---------------------------------------------------------------------------

def encode_query(
    *,
    round_id: int,
    ack_round: int,
    k: int,
    dims: int,
    weights: np.ndarray | Sequence[float],
    ack_dims: Sequence[int],
) -> bytes:
    weights_arr = np.asarray(weights, dtype="<f8")
    if weights_arr.shape != (dims,):
        raise ValueError(f"weights 形状应为 ({dims},)，实际 {weights_arr.shape}")
    ack_dims = [int(d) for d in ack_dims]
    if any(not (0 <= d < dims) for d in ack_dims):
        raise ValueError("ack 维号越界")
    parts = [
        QUERY_HEADER.pack(
            MAGIC_QUERY,
            int(round_id) & 0xFFFFFFFF,
            int(ack_round) & 0xFFFFFFFF,
            int(k),
            int(dims),
            len(ack_dims),
        ),
        weights_arr.tobytes(),
    ]
    for d in ack_dims:
        parts.append(U16.pack(d))
    return b"".join(parts)


@dataclass(frozen=True)
class QueryFrame:
    round_id: int
    ack_round: int
    k: int
    dims: int
    ack_dims: tuple[int, ...]
    weights: np.ndarray


def decode_query(body: bytes | bytearray) -> QueryFrame:
    if len(body) < QUERY_HEADER.size:
        raise ValueError("查询帧过短")
    magic, round_id, ack_round, k, dims, ack_count = QUERY_HEADER.unpack_from(body, 0)
    if magic != MAGIC_QUERY:
        raise ValueError(f"查询帧 magic 错误: {magic!r}")
    expected = query_size(dims, ack_count)
    if len(body) != expected:
        raise ValueError(f"查询帧长度 {len(body)} 与声明 {expected} 不一致")
    weights = np.frombuffer(body, dtype="<f8", count=dims, offset=QUERY_HEADER.size).copy()
    off = QUERY_HEADER.size + 8 * dims
    ack_dims = tuple(struct.unpack_from(f"<{ack_count}H", body, off)) if ack_count else ()
    return QueryFrame(
        round_id=round_id,
        ack_round=ack_round,
        k=k,
        dims=dims,
        ack_dims=ack_dims,
        weights=weights.astype(np.float64, copy=False),
    )


def encode_report(
    *,
    round_id: int,
    worker_id: int,
    loss: float,
    items: Sequence[tuple[int, float]],
) -> bytes:
    if not (0 <= worker_id < WORKER_COUNT):
        raise ValueError("worker_id 越界")
    parts = [
        REPORT_HEADER.pack(
            MAGIC_REPORT,
            int(round_id) & 0xFFFFFFFF,
            worker_id,
            len(items),
            float(loss),
        )
    ]
    for dim, value in items:
        parts.append(REPORT_ITEM.pack(int(dim), float(value)))
    return b"".join(parts)


@dataclass(frozen=True)
class ReportFrame:
    round_id: int
    worker_id: int
    loss: float
    items: tuple[tuple[int, float], ...]


def decode_report(body: bytes | bytearray) -> ReportFrame:
    if len(body) < REPORT_HEADER.size:
        raise ValueError("回报帧过短")
    magic, round_id, worker_id, count, loss = REPORT_HEADER.unpack_from(body, 0)
    if magic != MAGIC_REPORT:
        raise ValueError(f"回报帧 magic 错误: {magic!r}")
    expected = report_size(count)
    if len(body) != expected:
        raise ValueError(f"回报帧长度 {len(body)} 与声明 {expected} 不一致")
    items: list[tuple[int, float]] = []
    off = REPORT_HEADER.size
    for _ in range(count):
        dim, value = REPORT_ITEM.unpack_from(body, off)
        off += REPORT_ITEM.size
        items.append((dim, float(value)))
    return ReportFrame(round_id=round_id, worker_id=worker_id, loss=float(loss), items=tuple(items))


# ---------------------------------------------------------------------------
# 全局 Top-K 选择（含同值 tie-break）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Selected:
    worker: int
    dim: int
    value: float
    rank: int

    @property
    def abs_value(self) -> float:
        return abs(self.value)

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "worker": self.worker,
            "dim": self.dim,
            "value": self.value,
            "abs_value": abs(self.value),
        }


def selection_key(worker: int, dim: int, value: float) -> tuple[float, int, int]:
    """全局排序键：绝对值降序（用负绝对值），同值按进程号升序、维号升序。"""
    return (-abs(float(value)), int(worker), int(dim))


def local_topk(candidate: np.ndarray | Sequence[float], k: int) -> list[tuple[int, float]]:
    """单端本地 Top-m，m=min(K, dims)；端内同值按维号升序。"""
    c = np.asarray(candidate, dtype=np.float64)
    dims = c.shape[0]
    m = local_item_count(k, dims)
    if m == 0:
        return []
    # 先按 (-|c|, dim) 排序；稳定排序保证同值时维号升序
    order = sorted(range(dims), key=lambda j: (-abs(float(c[j])), j))
    return [(int(j), float(c[j])) for j in order[:m]]


def merge_global_topk(
    local_reports: Iterable[tuple[int, Sequence[tuple[int, float]]]],
    k: int,
) -> list[Selected]:
    """合并两端本地 Top-m 候选，执行全局 Top-K 选择。

    ``local_reports`` 为 ``[(worker_id, [(dim, value), ...]), ...]``。
    返回按全局顺序排好、带 rank（0 起）的 ``Selected`` 列表，长度 min(K, 2*dims)。
    """
    pool: list[tuple[int, int, float]] = []
    for worker_id, items in local_reports:
        for dim, value in items:
            pool.append((int(worker_id), int(dim), float(value)))
    pool.sort(key=lambda e: selection_key(e[0], e[1], e[2]))
    chosen = pool[: max(0, int(k))]
    return [Selected(worker=w, dim=d, value=v, rank=r) for r, (w, d, v) in enumerate(chosen)]


def brute_force_global_topk(
    candidates_by_worker: Sequence[np.ndarray], k: int
) -> list[Selected]:
    """仅供测试/独立校验：直接对两端完整 64 维候选做全局排序。"""
    pool: list[tuple[int, int, float]] = []
    for w, c in enumerate(candidates_by_worker):
        for d, v in enumerate(np.asarray(c, dtype=np.float64)):
            pool.append((w, d, float(v)))
    pool.sort(key=lambda e: selection_key(e[0], e[1], e[2]))
    return [Selected(worker=w, dim=d, value=v, rank=r) for r, (w, d, v) in enumerate(pool[:k])]


# ---------------------------------------------------------------------------
# 卡片端残量状态机（worker 进程内持有）
# ---------------------------------------------------------------------------

class WorkerCompressor:
    """单个卡片进程的训练状态：样本分片 + 残量 + 最近一轮候选缓存。

    线程/协程模型：FastAPI 异步端点中所有 NumPy 计算都是同步短块，事件循环内
    不会在一次 ``serve_query`` 中途交错，因此这里不加锁也能保证轮次串行语义
    （协调端另有 asyncio.Lock 保证同一时刻只有一轮）。

    轮次防错乱（修复超时迟到查询顶掉候选的问题）：
    - ``epoch`` 为训练代号，协调端每次 reset 单调 +1 并经 HTTP 头下发；
      非当前 epoch 的查询（上一代训练的迟到查询，**即使轮号更大**）一律拒绝。
    - ``latest_round`` 记录本端已接受的最新轮号，**只能单调递增、不能回退**；
      ``round_id < latest_round`` 的迟到查询一律拒绝，残量与待确认候选原样保留。
    - ``round_id == latest_round`` 视为同一轮的重试（允许换 K），幂等重放。
    """

    def __init__(self, worker_id: int, x: np.ndarray, y: np.ndarray, dims: int = DIMS):
        self.worker_id = int(worker_id)
        self.x = x
        self.y = y
        self.dims = dims
        self.epoch = 0
        self._reset_fields()

    def reset_state(self, epoch: int | None = None) -> None:
        """恢复到初始状态：残量清零、缓存清空、计数清零、链路恢复。

        ``epoch`` 给定时切换到指定训练代号（协调端 reset 下发）；
        不给定时代号 +1（本端单独重置时也要让旧训练的在途查询全部失效）。
        任何情况下最新轮号都回到 -1，绝不回退到一个更旧的代号。
        """
        if epoch is None:
            self.epoch = int(self.epoch) + 1
        else:
            self.epoch = max(int(self.epoch), int(epoch))
        self._reset_fields()

    def _reset_fields(self) -> None:
        self.residual = np.zeros(self.dims, dtype=np.float64)
        self.offline = False
        self.rounds_served = 0
        self.gradient_computes = 0
        self.ack_applied_count = 0
        self.rx_bytes = 0
        self.tx_bytes = 0
        self.stale_rejected = 0
        self.stale_rejected_bytes = 0
        self.last_loss: float | None = None
        self.latest_round: int = -1
        self.last_round_id: int | None = None
        self.last_candidate: np.ndarray | None = None
        self._pending_round = -1
        self._pending_candidate: np.ndarray | None = None
        self.applied_ack_round = -1

    # -- 残量 ack 应用（针对已提交的上一轮，幂等） ---------------------------

    def _apply_ack(self, ack_round: int, ack_dims: Sequence[int]) -> None:
        """把 ``ack_round`` 那一轮的全局入选反馈应用到残量。

        绝对赋值而非累加：``r_new[j] = c_ack[j]``（未入选）或 ``0``（入选）。
        重复送达同一 ack 时直接跳过，保证失败重试不产生双重累积。
        """
        if ack_round == ACK_NONE:
            return
        if self.applied_ack_round >= ack_round:
            return
        if self._pending_round != ack_round or self._pending_candidate is None:
            # 正常链路下不会发生（ack 对应的查询一定在本进程处理过）；
            # 若状态被重置等异常，保守起见不猜测，直接以零残量继续。
            self.applied_ack_round = max(self.applied_ack_round, ack_round)
            return
        c = self._pending_candidate
        new_r = c.copy()
        for d in ack_dims:
            if 0 <= d < self.dims:
                new_r[d] = 0.0
        self.residual = new_r
        self.applied_ack_round = ack_round
        self.ack_applied_count += 1

    # -- 轮次守卫：拒绝迟到查询，最新轮号不回退，残量/候选原样保留 -----------

    def reject_if_stale(self, *, epoch: int, round_id: int) -> None:
        """失效查询守卫。命中即抛 :class:`StaleQueryError`，不改动任何状态。

        1. 训练代号不匹配（reset 后的旧训练查询，轮号再大也拒绝）；
        2. 轮号落后于本端最新轮号（重试轮/下一轮已提交后的迟到原查询）。
        同轮号重试（``round_id == latest_round``）放行，允许改 K 重算。
        """
        if int(epoch) != self.epoch:
            raise StaleQueryError(
                "stale_epoch", round_id=int(round_id), latest_round=self.latest_round,
                epoch=int(epoch), latest_epoch=self.epoch,
            )
        if int(round_id) < self.latest_round:
            raise StaleQueryError(
                "stale_round", round_id=int(round_id), latest_round=self.latest_round,
                epoch=int(epoch), latest_epoch=self.epoch,
            )

    # -- 处理一轮梯度查询（纯计算 + 合法 ack 推进，不做任何轮次提交） -------

    def serve_query(
        self, *, round_id: int, ack_round: int, ack_dims: Sequence[int], k: int,
        weights: np.ndarray | Sequence[float], epoch: int | None = None,
    ) -> tuple[list[tuple[int, float]], float, np.ndarray]:
        """返回 ``(本地 Top-K 条目, 本端损失, 完整候选 c)``。

        入口先做轮次守卫：旧 epoch 或落后轮号的查询直接抛
        :class:`StaleQueryError`，残量与待确认候选原样保留、最新轮号不回退。
        通过守卫后，残量只在入口处应用上一已提交轮的 ack（同轮重试时
        ``applied_ack_round`` 去重保证只结算一次）；当前轮候选缓存到
        ``_pending_candidate``，供下一轮 ack 使用。同轮号重试允许换 K，
        卡端按新 K 回报。
        """
        if epoch is not None:
            self.reject_if_stale(epoch=int(epoch), round_id=int(round_id))
        self._apply_ack(int(ack_round), ack_dims)
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (self.dims,):
            raise ValueError(f"权重维度应为 {self.dims}，收到 {w.shape}")
        grad, loss = linear_grad_and_loss(self.x, self.y, w)
        self.gradient_computes += 1
        candidate = grad + self.residual
        items = local_topk(candidate, k)

        self._pending_round = int(round_id)
        self._pending_candidate = candidate.copy()
        self.last_candidate = candidate.copy()
        self.last_loss = loss
        self.latest_round = int(round_id)
        self.last_round_id = int(round_id)
        self.rounds_served += 1
        return items, loss, candidate

    def debug_candidate(self, weights: np.ndarray | Sequence[float]) -> dict:
        """调试/独立校验用：在给定权重上计算新鲜梯度、当前残量与候选，不改动状态。"""
        w = np.asarray(weights, dtype=np.float64)
        grad, loss = linear_grad_and_loss(self.x, self.y, w)
        candidate = grad + self.residual
        return {
            "gradient": grad.tolist(),
            "residual": self.residual.tolist(),
            "candidate": candidate.tolist(),
            "loss": loss,
            "gradient_norm": float(np.linalg.norm(grad)),
            "residual_norm": float(np.linalg.norm(self.residual)),
        }

    def state_summary(self) -> dict:
        return {
            "worker_id": self.worker_id,
            "dims": self.dims,
            "n_samples": int(self.x.shape[0]),
            "scale": WORKER_SCALES[self.worker_id],
            "offline": bool(self.offline),
            "epoch": int(self.epoch),
            "latest_round": int(self.latest_round),
            "rounds_served": self.rounds_served,
            "gradient_computes": self.gradient_computes,
            "ack_applied_count": self.ack_applied_count,
            "stale_rejected": self.stale_rejected,
            "stale_rejected_bytes": self.stale_rejected_bytes,
            "rx_bytes": self.rx_bytes,
            "tx_bytes": self.tx_bytes,
            "last_round_id": self.last_round_id,
            "last_loss": self.last_loss,
            "residual_norm": float(np.linalg.norm(self.residual)),
            "residual": self.residual.tolist(),
            "applied_ack_round": self.applied_ack_round,
        }
