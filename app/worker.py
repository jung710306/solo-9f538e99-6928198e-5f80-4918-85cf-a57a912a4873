"""卡片端（worker）FastAPI 进程。

每个进程对应一张卡/一个独立进程，持有：
- 本端等量的 64 维线性回归样本分片（固定种子，可复现）；
- 本端残量向量与最近一轮候选缓存。

对外接口（除文档外）：
- ``GET  /health``                 存活探针（链路断开标志也会透出）
- ``POST /v1/gradient``            二进制梯度查询：收 GCQ1 帧，回 GCR1 帧
- ``GET  /v1/state``               残量范数/计数/链路状态（JSON，便于核对）
- ``POST /v1/control/link``        注入/解除“本端失联” ``{"down": bool}``
- ``POST /v1/control/reset``       重置本端训练状态（可携带协调端 epoch）
- ``POST /v1/control/hold``        暂扣下一条匹配的梯度查询或回报（本地延迟注入）
- ``POST /v1/control/hold/release`` 放行被暂扣的消息（模拟“迟到”）
- ``GET  /v1/control/hold``        查看暂扣规则与在途暂扣消息
- ``POST /v1/debug/candidate``     用给定权重纯计算候选（独立校验用，不改状态）

轮次防错乱
----------
- 协调端每个训练代号（epoch，reset 单调 +1）经请求头 ``X-SCT-Epoch`` 下发，
  非当前 epoch 的查询返回 **410 stale_epoch**（reset 前旧训练的迟到查询，
  即使轮号更大也拒绝）；
- 轮号落后于本端 ``latest_round`` 的查询返回 **409 stale_round``，
  残量与待确认候选原样保留，最新轮号不回退；
- 同轮号查询视为重试（允许换 K），ack 经去重只结算一次。

梯度端点在 ``offline=True`` 时直接返回 503，模拟该卡失联；协调端据此把
本轮标记为未完成且不提交任何状态。
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .core import (
    DIMS,
    StaleQueryError,
    WorkerCompressor,
    decode_query,
    encode_report,
    make_shard,
    make_true_weights,
)

WORKER_ID = int(os.environ.get("SCT_WORKER_ID", "0"))
if WORKER_ID not in (0, 1):
    raise RuntimeError(f"SCT_WORKER_ID 只能是 0 或 1，当前 {WORKER_ID!r}")

DIMS_ENV = int(os.environ.get("SCT_DIMS", str(DIMS)))
# 暂扣消息的最长等待秒数，防止测试异常时请求永久挂住
HOLD_MAX_WAIT = float(os.environ.get("SCT_HOLD_MAX_WAIT", "120"))

_true_w = make_true_weights(DIMS_ENV)
_X, _Y = make_shard(WORKER_ID, dims=DIMS_ENV, true_w=_true_w)
compressor = WorkerCompressor(WORKER_ID, _X, _Y, dims=DIMS_ENV)

_telemetry_off = {"tracing": False, "metrics": False, "logs": False}
try:
    app = FastAPI(
        title=f"传感器标定 · 卡片端 worker-{WORKER_ID}",
        description=(
            "双端 Top-K 稀疏梯度训练的卡片进程。梯度交换使用 application/octet-stream "
            "二进制帧（GCQ1 查询 / GCR1 回报），正文字节数严格可计。"
            "支持暂扣查询/回报以在本地确定性地制造迟到消息。"
        ),
        version="1.1.0",
        telemetry=_telemetry_off,  # 关闭 native telemetry，规避部分环境下日志探针签名不兼容
    )
except TypeError:  # 旧版 FastAPI 无 telemetry 参数
    app = FastAPI(
        title=f"传感器标定 · 卡片端 worker-{WORKER_ID}",
        description=(
            "双端 Top-K 稀疏梯度训练的卡片进程。梯度交换使用 application/octet-stream "
            "二进制帧（GCQ1 查询 / GCR1 回报），正文字节数严格可计。"
            "支持暂扣查询/回报以在本地确定性地制造迟到消息。"
        ),
        version="1.1.0",
    )


# ---------------------------------------------------------------------------
# 本地故障注入：暂扣（hold）查询或回报，稍后放行 => 确定性“迟到消息”
# ---------------------------------------------------------------------------

class HoldController:
    """一次性暂扣规则：下一条匹配 phase 的梯度消息在卡端挂起，直到放行。

    与 503 失联不同，暂扣期间消息留在本端、协调端按超时处理；放行后该消息
    才真正进入处理流程，从而可复现“原查询超时、重试与下一轮已提交后，
    迟到原查询才送达”的现场。规则一次性生效（匹配一条即注销），
    因此同轮的重试查询不会被再次暂扣。
    """

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._rule_phase: str | None = None
        self._rule_round: int | None = None
        self._parked: list[dict[str, Any]] = []
        self._seq = 0

    async def arm(self, phase: str, round_id: int | None) -> dict[str, Any]:
        async with self._lock:
            self._rule_phase = phase
            self._rule_round = None if round_id is None else int(round_id)
            return {"armed": True, "phase": phase, "round": self._rule_round}

    def _matches_locked(self, phase: str, round_id: int | None) -> bool:
        if self._rule_phase != phase:
            return False
        if self._rule_round is None:
            return True
        return int(round_id) == self._rule_round

    async def maybe_park(self, phase: str, round_id: int | None,
                         body: bytes, epoch: int | None) -> dict[str, Any] | None:
        """命中规则则登记并返回挂起句柄（同时注销一次性规则），否则返回 None。"""
        async with self._lock:
            if not self._matches_locked(phase, round_id):
                return None
            self._rule_phase = None
            self._rule_round = None
            self._seq += 1
            ticket = {
                "id": self._seq,
                "phase": phase,
                "round": None if round_id is None else int(round_id),
                "epoch": None if epoch is None else int(epoch),
                "body_len": len(body),
                "event": asyncio.Event(),
                "released": False,
            }
            self._parked.append(ticket)
            return ticket

    async def release_all(self) -> dict[str, Any]:
        async with self._lock:
            tickets = list(self._parked)
            for t in tickets:
                t["released"] = True
                t["event"].set()
            self._parked.clear()
        return {"released": len(tickets),
                "tickets": [{"id": t["id"], "phase": t["phase"], "round": t["round"]}
                            for t in tickets]}

    async def clear(self) -> dict[str, Any]:
        """放弃暂扣规则并放行所有在途消息（reset 时调用，避免请求泄漏）。"""
        async with self._lock:
            n_rule = 0 if self._rule_phase is None else 1
            self._rule_phase = None
            self._rule_round = None
            tickets = list(self._parked)
            for t in tickets:
                t["released"] = True
                t["event"].set()
            self._parked.clear()
        return {"cleared_rules": n_rule, "released_parked": len(tickets)}

    async def snapshot(self) -> dict[str, Any]:
        async with self._lock:
            return {
                "armed_phase": self._rule_phase,
                "armed_round": self._rule_round,
                "parked": [{"id": t["id"], "phase": t["phase"], "round": t["round"],
                            "epoch": t["epoch"], "body_len": t["body_len"]}
                           for t in self._parked],
            }


holder = HoldController()


class LinkIn(BaseModel):
    down: bool = Field(description="true=模拟本端失联（梯度端点返回 503）；false=恢复")


class ResetIn(BaseModel):
    acknowledge: bool = Field(default=True, description="保留字段，重置总是执行")
    epoch: int | None = Field(default=None, description="协调端下发的训练代号；缺省时本端代号 +1")


class CandidateIn(BaseModel):
    weights: list[float] = Field(..., description=f"长度 {DIMS_ENV} 的权重向量")


class HoldIn(BaseModel):
    phase: str = Field(..., description="暂扣对象：query=下一条梯度查询；report=下一条回报（查询照常处理）")
    round: int | None = Field(default=None, description="可选：只暂扣该轮号的消息；缺省匹配下一条对应 phase 的消息")


# ---------------------------------------------------------------------------
# 控制 / 状态
# ---------------------------------------------------------------------------

@app.get("/health", tags=["控制"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "sensor-worker",
        "worker_id": WORKER_ID,
        "dims": DIMS_ENV,
        "epoch": compressor.epoch,
        "latest_round": compressor.latest_round,
        "offline": compressor.offline,
        "rounds_served": compressor.rounds_served,
    }


@app.get("/v1/state", tags=["状态查询"])
def get_state() -> dict[str, Any]:
    """返回本端残量、字节计数与链路状态（残量完整向量也一并给出，便于核对）。"""
    return compressor.state_summary()


@app.post("/v1/control/link", tags=["故障注入"])
def set_link(body: LinkIn) -> dict[str, Any]:
    """模拟一端失联 / 恢复。

    断开后 ``/v1/gradient`` 立即返回 HTTP 503（进程仍存活，可被重新接通），
    用于确定性地演练“一端失联 → 本轮未完成 → 恢复后重试”。
    """
    compressor.offline = bool(body.down)
    return {"ok": True, "worker_id": WORKER_ID, "link": "down" if body.down else "up",
            "offline": compressor.offline}


@app.post("/v1/control/reset", tags=["控制"])
async def reset_state(body: ResetIn | None = None) -> dict[str, Any]:
    """重置本端残量、缓存、字节计数并恢复链路（样本数据不变，种子固定）。

    训练代号 epoch 切换到协调端下发值（或缺省自增），使 reset 前所有在途
    查询/回报全部失效；同时放行被暂扣的消息，避免请求悬挂。
    """
    epoch = body.epoch if body is not None else None
    cleared = await holder.clear()
    compressor.reset_state(epoch=epoch)
    return {"ok": True, "worker_id": WORKER_ID, "reset": True,
            "hold_cleared": cleared, "state": compressor.state_summary()}


@app.post("/v1/control/hold", tags=["故障注入-延迟"])
async def arm_hold(body: HoldIn) -> JSONResponse:
    """暂扣下一条匹配的梯度查询或回报（本地制造延迟/迟到消息）。

    - ``{"phase":"query","round":0}``：下一条轮 0 查询在卡端挂起，
      协调端等到超时；随后用 ``/v1/control/hold/release`` 放行，
      该查询才真正被处理（此时重试轮/下一轮可能已提交）。
    - ``{"phase":"report","round":0}``：查询照常计算，只暂扣回报，
      模拟“卡端算完后回报超时”；放行后可验证同轮换 K 重试的计算次数。
    规则一次性生效。
    """
    if body.phase not in ("query", "report"):
        return JSONResponse(status_code=422,
                            content={"error": "bad_phase", "detail": "phase 只能是 query 或 report"})
    info = await holder.arm(body.phase, body.round)
    return JSONResponse(content={"ok": True, "worker_id": WORKER_ID, **info,
                                 "release": "POST /v1/control/hold/release"})


@app.post("/v1/control/hold/release", tags=["故障注入-延迟"])
async def release_hold() -> dict[str, Any]:
    """放行所有被暂扣的消息，使其继续处理（用于模拟迟到送达）。"""
    info = await holder.release_all()
    return {"ok": True, "worker_id": WORKER_ID, **info}


@app.get("/v1/control/hold", tags=["故障注入-延迟"])
async def hold_view() -> dict[str, Any]:
    """查看当前暂扣规则与在途暂扣消息。"""
    return {"worker_id": WORKER_ID, **(await holder.snapshot())}


@app.post("/v1/debug/candidate", tags=["调试/校验"])
def debug_candidate(body: CandidateIn) -> dict[str, Any]:
    """在给定权重上纯计算 ``g + r`` 候选与损失，不修改任何训练状态。"""
    if len(body.weights) != DIMS_ENV:
        return JSONResponse(
            status_code=422,
            content={"error": "bad_weights", "detail": f"需要 {DIMS_ENV} 维，收到 {len(body.weights)} 维"},
        )
    return {"worker_id": WORKER_ID, **compressor.debug_candidate(body.weights)}


# ---------------------------------------------------------------------------
# 梯度交换
# ---------------------------------------------------------------------------

@app.post("/v1/gradient", tags=["梯度交换"])
async def gradient_exchange(request: Request) -> Response:
    """接收 GCQ1 梯度查询帧，计算本端梯度+残量候选，回报本地 Top-K 的 GCR1 帧。

    计入限额的正文：请求体（查询正文）与响应体（回报正文），字节数在协调端
    与本端计数器中都按实际线上正文长度统计。被轮次守卫拒绝的迟到查询不计入
    训练收发字节（单独计入 stale_rejected_bytes）。
    """
    body = await request.body()
    try:
        epoch_hdr = request.headers.get("X-SCT-Epoch")
        epoch = int(epoch_hdr) if epoch_hdr is not None else compressor.epoch
    except ValueError:
        return JSONResponse(status_code=400,
                            content={"error": "bad_epoch_header", "detail": f"X-SCT-Epoch={epoch_hdr!r}"})

    if compressor.offline:
        # 紧凑固定正文，便于失败轮字节台账精确对账
        return JSONResponse(
            status_code=503,
            content={"error": "link_down", "worker": WORKER_ID},
        )

    try:
        query = decode_query(body)
    except Exception as exc:  # 协议错误不产生任何状态变更
        return JSONResponse(status_code=400, content={"error": "bad_query_frame", "detail": str(exc)})

    if query.dims != DIMS_ENV:
        return JSONResponse(
            status_code=422,
            content={"error": "bad_dims", "detail": f"帧声明 {query.dims} 维，本端为 {DIMS_ENV} 维"},
        )

    # 本地延迟注入：暂扣查询（放行后才进入处理，模拟迟到送达）
    ticket = await holder.maybe_park("query", query.round_id, body, epoch)
    if ticket is not None:
        try:
            await asyncio.wait_for(ticket["event"].wait(), timeout=HOLD_MAX_WAIT)
        except asyncio.TimeoutError:
            pass

    try:
        items, loss, _candidate = compressor.serve_query(
            round_id=query.round_id,
            ack_round=query.ack_round,
            ack_dims=query.ack_dims,
            k=query.k,
            weights=query.weights,
            epoch=epoch,
        )
        report = encode_report(
            round_id=query.round_id,
            worker_id=WORKER_ID,
            loss=loss,
            items=items,
        )
    except StaleQueryError as exc:
        # 迟到查询被拒绝：残量/候选/最新轮号一律不变，只记拒绝计数
        compressor.stale_rejected += 1
        compressor.stale_rejected_bytes += len(body)
        return JSONResponse(
            status_code=410 if exc.kind == "stale_epoch" else 409,
            content={
                "error": exc.kind,
                "worker": WORKER_ID,
                "query_round": exc.round_id,
                "latest_round": exc.latest_round,
                "query_epoch": exc.epoch,
                "latest_epoch": exc.latest_epoch,
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": "compute_failed", "detail": str(exc)})

    # 查询通过守卫并完成计算：查询正文确已收到，立即记 rx（被拒查询不进训练字节）。
    # tx 要等回报真正放行发送后才记（被暂扣的回报在线上尚未发出）。
    compressor.rx_bytes += len(body)

    # 本地延迟注入：暂扣回报（查询已算完，模拟“回报超时”）。
    # 记账放在暂扣检查之后：被暂扣即线上未发出，不计 tx_bytes；放行重放后才记账。
    ticket = await holder.maybe_park("report", query.round_id, report, epoch)
    if ticket is not None:
        try:
            await asyncio.wait_for(ticket["event"].wait(), timeout=HOLD_MAX_WAIT)
        except asyncio.TimeoutError:
            pass

    compressor.tx_bytes += len(report)

    return Response(
        content=report,
        media_type="application/octet-stream",
        headers={
            "X-SCT-Worker": str(WORKER_ID),
            "X-SCT-Epoch": str(compressor.epoch),
            "X-SCT-Round": str(query.round_id),
            "X-SCT-Report-Bytes": str(len(report)),
        },
    )


@app.get("/", include_in_schema=False)
def root() -> dict[str, Any]:
    return {
        "service": "sensor-cal-worker",
        "worker_id": WORKER_ID,
        "docs": "/docs",
        "health": "/health",
        "gradient_endpoint": "POST /v1/gradient (binary GCQ1/GCR1)",
        "hold_endpoints": (
            "POST /v1/control/hold, POST /v1/control/hold/release, GET /v1/control/hold"
        ),
    }
