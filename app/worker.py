"""卡片端（worker）FastAPI 进程。

每个进程对应一张卡/一个独立进程，持有：
- 本端等量的 64 维线性回归样本分片（固定种子，可复现）；
- 本端残量向量与最近一轮候选缓存。

对外接口（除文档外）：
- ``GET  /health``                 存活探针（链路断开标志也会透出）
- ``POST /v1/gradient``            二进制梯度查询：收 GCQ1 帧，回 GCR1 帧
- ``GET  /v1/state``               残量范数/计数/链路状态（JSON，便于核对）
- ``POST /v1/control/link``        注入/解除“本端失联” ``{"down": bool}``
- ``POST /v1/control/reset``       重置本端训练状态
- ``POST /v1/debug/candidate``      用给定权重纯计算候选（独立校验用，不改状态）

梯度端点在 ``offline=True`` 时直接返回 503，模拟该卡失联；协调端据此把
本轮标记为未完成且不提交任何状态。
"""

from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

from .core import (
    DIMS,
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

_true_w = make_true_weights(DIMS_ENV)
_X, _Y = make_shard(WORKER_ID, dims=DIMS_ENV, true_w=_true_w)
compressor = WorkerCompressor(WORKER_ID, _X, _Y, dims=DIMS_ENV)

app = FastAPI(
    title=f"传感器标定 · 卡片端 worker-{WORKER_ID}",
    description=(
        "双端 Top-K 稀疏梯度训练的卡片进程。梯度交换使用 application/octet-stream "
        "二进制帧（GCQ1 查询 / GCR1 回报），正文字节数严格可计。"
    ),
    version="1.0.0",
)


class LinkIn(BaseModel):
    down: bool = Field(description="true=模拟本端失联（梯度端点返回 503）；false=恢复")


class ResetIn(BaseModel):
    acknowledge: bool = Field(default=True, description="保留字段，重置总是执行")


class CandidateIn(BaseModel):
    weights: list[float] = Field(..., description=f"长度 {DIMS_ENV} 的权重向量")


@app.get("/health", tags=["控制"])
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "sensor-worker",
        "worker_id": WORKER_ID,
        "dims": DIMS_ENV,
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
def reset_state(_: ResetIn | None = None) -> dict[str, Any]:
    """重置本端残量、缓存、字节计数并恢复链路（样本数据不变，种子固定）。"""
    compressor.reset_state()
    return {"ok": True, "worker_id": WORKER_ID, "reset": True, "state": compressor.state_summary()}


@app.post("/v1/debug/candidate", tags=["调试/校验"])
def debug_candidate(body: CandidateIn) -> dict[str, Any]:
    """在给定权重上纯计算 ``g + r`` 候选与损失，不修改任何训练状态。"""
    if len(body.weights) != DIMS_ENV:
        return JSONResponse(
            status_code=422,
            content={"error": "bad_weights", "detail": f"需要 {DIMS_ENV} 维，收到 {len(body.weights)} 维"},
        )
    return {"worker_id": WORKER_ID, **compressor.debug_candidate(body.weights)}


@app.post("/v1/gradient", tags=["梯度交换"])
async def gradient_exchange(request: Request) -> Response:
    """接收 GCQ1 梯度查询帧，计算本端梯度+残量候选，回报本地 Top-K 的 GCR1 帧。

    计入限额的正文：请求体（查询正文）与响应体（回报正文），字节数在协调端
    与本端计数器中都按实际线上正文长度统计。
    """
    body = await request.body()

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

    try:
        items, loss, _candidate = compressor.serve_query(
            round_id=query.round_id,
            ack_round=query.ack_round,
            ack_dims=query.ack_dims,
            k=query.k,
            weights=query.weights,
        )
        report = encode_report(
            round_id=query.round_id,
            worker_id=WORKER_ID,
            loss=loss,
            items=items,
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"error": "compute_failed", "detail": str(exc)})

    # 实际正文记账（与协调端对账口径一致：只计 HTTP 正文，不计头部）
    compressor.rx_bytes += len(body)
    compressor.tx_bytes += len(report)

    return Response(
        content=report,
        media_type="application/octet-stream",
        headers={
            "X-SCT-Worker": str(WORKER_ID),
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
    }
