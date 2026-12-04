#!/usr/bin/env python3
"""端到端自测：对运行中的 Compose 栈（或 scripts/run_local.sh 启动的本地三进程）
执行完整场景并做独立核对。

用法：
  python scripts/selftest.py \
      [--base-url http://localhost:8000] \
      [--worker0-url http://localhost:8001] \
      [--worker1-url http://localhost:8002] \
      [--rounds 12] [--k 4]

在 Docker Compose 中：
  docker compose --profile test run --rm selftest
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
import time
from typing import Any

import httpx


class Reporter:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.lines: list[str] = []

    def check(self, name: str, cond: bool, detail: str = "") -> bool:
        if cond:
            self.passed += 1
            msg = f"  ✅ {name}" + (f" — {detail}" if detail else "")
            print(msg)
            self.lines.append(msg)
            return True
        self.failed += 1
        msg = f"  ❌ {name}" + (f" — {detail}" if detail else "")
        print(msg)
        self.lines.append(msg)
        return False

    def section(self, title: str) -> None:
        print(f"\n{'='*78}\n{title}\n{'='*78}")


def wait_for(url: str, path: str = "/health", timeout: float = 40.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}{path}", timeout=3.0)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except httpx.HTTPError as exc:
            last = type(exc).__name__
        time.sleep(0.5)
    raise RuntimeError(f"等待 {url}{path} 就绪超时（{last}）")


def brute_topk_pairs(cands: list[list[float]], k: int) -> list[tuple[int, int]]:
    pool: list[tuple[float, int, int]] = []
    for w, vec in enumerate(cands):
        for d, v in enumerate(vec):
            pool.append((-abs(float(v)), w, d))
    pool.sort(key=lambda t: (t[0], t[1], t[2]))
    return [(w, d) for _, w, d in pool[:k]]


def close_vec(a: list[float], b: list[float], tol: float = 1e-9) -> bool:
    return len(a) == len(b) and all(math.isclose(x, y, rel_tol=1e-12, abs_tol=tol) for x, y in zip(a, b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--worker0-url", default="http://127.0.0.1:8011")
    ap.add_argument("--worker1-url", default="http://127.0.0.1:8012")
    ap.add_argument("--rounds", type=int, default=12, help="连续训练总轮数（含第 0 轮）")
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()

    coord = args.base_url.rstrip("/")
    wurls = [args.worker0_url.rstrip("/"), args.worker1_url.rstrip("/")]
    k = args.k
    rep = Reporter()

    print(f"协调端: {coord}\nworker0: {wurls[0]}\nworker1: {wurls[1]}  K={k}  连续轮数={args.rounds}")

    # 0) 就绪与 /docs
    wait_for(coord)
    for u in wurls:
        wait_for(u)
    docs = httpx.get(f"{coord}/docs", timeout=5)
    rep.check("GET /docs 可访问", docs.status_code == 200, f"status={docs.status_code}")
    spec = httpx.get(f"{coord}/openapi.json", timeout=5).json()
    for path in ("/v1/config", "/v1/round", "/v1/state", "/v1/estimate",
                 "/v1/control/disconnect", "/v1/control/reconnect", "/v1/control/reset"):
        rep.check(f"OpenAPI 含 {path}", path in spec["paths"])

    # 1) 重置到干净状态
    r = httpx.post(f"{coord}/v1/control/reset", json={}, timeout=10)
    rep.check("重置协调端+两端", r.status_code == 200 and r.json()["ok"], str(r.json().get("workers")))

    # 2) 字节预算与 K=4 压缩对照
    est = httpx.get(f"{coord}/v1/estimate", params={"k": k}, timeout=5).json()
    cap = int(est["cap_recommended"])  # K=4 时 = 稳态预算 + 64
    print("\n[字节预算实测/协议计算]")
    for key in ("query_bytes_worker0", "report_bytes_worker0",
                "sparse_round_bytes_planned", "sparse_round_bytes_steady",
                "full_gradient_report_bytes_each", "full_gradient_report_bytes_both",
                "full_exchange_bytes_first", "cap_recommended"):
        print(f"  {key:42s} = {est[key]} B")
    rep.check("推荐上限覆盖 K 轮稳态预算", cap >= est["sparse_round_bytes_steady"],
              f"cap={cap} steady={est['sparse_round_bytes_steady']}")
    rep.check("K=4 额度小于两端完整梯度正文", cap < est["full_gradient_report_bytes_both"],
              f"cap={cap} < full_both={est['full_gradient_report_bytes_both']}")
    rep.check("K=4 实际稀疏轮预算小于完整梯度",
              est["sparse_round_bytes_steady"] < est["full_gradient_report_bytes_both"],
              f"{est['sparse_round_bytes_steady']} < {est['full_gradient_report_bytes_both']}")

    # 3) 配额不足 → 本轮不发送、状态照旧
    httpx.post(f"{coord}/v1/config", json={"k": k, "max_payload_bytes": 100}, timeout=5)
    st0 = httpx.get(f"{coord}/v1/state", timeout=5).json()
    ws0_before = httpx.get(f"{wurls[0]}/v1/state", timeout=5).json()
    rr = httpx.post(f"{coord}/v1/round", timeout=30).json()
    st0b = httpx.get(f"{coord}/v1/state", timeout=5).json()
    ws0_after = httpx.get(f"{wurls[0]}/v1/state", timeout=5).json()
    rep.check("超小配额轮次被拒(quota_exceeded)", rr["status"] == "failed" and rr["reason"] == "quota_exceeded",
              f"status={rr['status']} reason={rr['reason']} planned={rr.get('bytes_planned')}")
    rep.check("配额失败时步号不变", st0b["step"] == st0["step"] == 0)
    rep.check("配额失败时权重仍为零", all(abs(x) < 1e-15 for x in st0b["weights"]))
    rep.check("配额失败时未发送任何梯度正文(worker0 rx=0)",
              ws0_after["rx_bytes"] == ws0_before["rx_bytes"] == 0,
              f"rx {ws0_before['rx_bytes']} -> {ws0_after['rx_bytes']}")
    rep.check("配额失败记录实际字节为 0", rr["bytes_actual"] == 0 and rr["messages"] == [])

    # 4) 填入正式 K 与上限（模拟在 /docs 点 Try it out）
    cfg = httpx.post(f"{coord}/v1/config", json={"k": k, "max_payload_bytes": cap}, timeout=5).json()
    rep.check("配置 K/上限生效", cfg["config"]["k"] == k and cfg["config"]["max_payload_bytes"] == cap,
              f"k={cfg['config']['k']} cap={cfg['config']['max_payload_bytes']}")
    bad = httpx.post(f"{coord}/v1/config", json={"k": 0, "max_payload_bytes": 100}, timeout=5)
    rep.check("非法 K 被 422 拒绝", bad.status_code == 422, f"status={bad.status_code}")
    bad2 = httpx.post(f"{coord}/v1/config", json={"k": 4, "max_payload_bytes": -1}, timeout=5)
    rep.check("非法上限被 422 拒绝", bad2.status_code == 422, f"status={bad2.status_code}")

    # 5) 首轮两端梯度量级明显不同（独立向 worker 调试口要候选/梯度）
    dbg0 = httpx.post(f"{wurls[0]}/v1/debug/candidate", json={"weights": [0.0] * 64}, timeout=5).json()
    dbg1 = httpx.post(f"{wurls[1]}/v1/debug/candidate", json={"weights": [0.0] * 64}, timeout=5).json()
    ratio = dbg0["gradient_norm"] / max(dbg1["gradient_norm"], 1e-12)
    print(f"\n[首轮梯度量级] worker0 ||g||={dbg0['gradient_norm']:.4f} "
          f"worker1 ||g||={dbg1['gradient_norm']:.4f}  ratio={ratio:.2f}")
    rep.check("两端首轮梯度量级明显不同(比值>3)", ratio > 3.0, f"ratio={ratio:.2f}")

    committed_recs: list[dict[str, Any]] = []
    loss_series: list[float] = []

    def verify_round(rec: dict[str, Any], w_before: list[float], tag: str) -> None:
        # 5a) 入选项数量、排序与 tie-break 键
        sel = rec["selected"]
        rep.check(f"{tag}: 入选项数量=K", len(sel) == k, f"len={len(sel)}")
        keys = [(-abs(s["value"]), s["worker"], s["dim"]) for s in sel]
        rep.check(f"{tag}: 全局排序正确(|v|降,进程,维)", keys == sorted(keys),
                  f"order={[(s['worker'], s['dim']) for s in sel]}")
        rep.check(f"{tag}: rank 连续", [s["rank"] for s in sel] == list(range(len(sel))))

        # 5b) 独立暴力全局 Top-K（直接问两端完整候选），与服务端选择逐一对账
        c0 = httpx.post(f"{wurls[0]}/v1/debug/candidate", json={"weights": w_before}, timeout=5).json()
        c1 = httpx.post(f"{wurls[1]}/v1/debug/candidate", json={"weights": w_before}, timeout=5).json()
        brute = brute_topk_pairs([c0["candidate"], c1["candidate"]], k)
        got = [(s["worker"], s["dim"]) for s in sel]
        rep.check(f"{tag}: 与 128 坐标暴力 Top-K 完全一致", got == brute,
                  f"service={got} brute={brute}")

        # 5c) 更新算术：未选项按零、两端平均、lr 步长
        st = httpx.get(f"{coord}/v1/state", timeout=5).json()
        lr = st["learning_rate"]
        w_exp = list(w_before)
        for s in sel:
            w_exp[s["dim"]] -= (lr / 2.0) * s["value"]
        rep.check(f"{tag}: 权重更新与稀疏平均公式一致", close_vec(st["weights"], w_exp),
                  f"max|dw|={max(abs(a-b) for a,b in zip(st['weights'], w_exp)):.2e}")

        # 5d) 字节台账：消息之和 == bytes_actual；总额 ≤ 上限；且 < 完整两端梯度
        msg_sum = sum(m["body_bytes"] for m in rec["messages"])
        rep.check(f"{tag}: 台账字节和==bytes_actual", msg_sum == rec["bytes_actual"],
                  f"sum={msg_sum} actual={rec['bytes_actual']}")
        rep.check(f"{tag}: 实际通信 ≤ 配置上限", rec["bytes_actual"] <= cap,
                  f"actual={rec['bytes_actual']} cap={cap}")
        rep.check(f"{tag}: 实际通信 < 两端完整梯度(1318B 量级)",
                  rec["bytes_actual"] < est["full_gradient_report_bytes_both"],
                  f"actual={rec['bytes_actual']} < full={est['full_gradient_report_bytes_both']}")
        rep.check(f"{tag}: 每轮恰有 4 个正文(2查询+2回报)", len(rec["messages"]) == 4,
                  f"messages={[(m['worker'], m['kind'], m['body_bytes']) for m in rec['messages']]}")

    # 6) 连续训练（第 0 轮 + 后续 rounds-1 轮）
    rep.section(f"连续训练 {args.rounds} 轮（K={k}, cap={cap}B, lr 由配置）")
    for t in range(args.rounds):
        st = httpx.get(f"{coord}/v1/state", timeout=5).json()
        w_before = st["weights"]
        rec = httpx.post(f"{coord}/v1/round", timeout=30).json()
        if rec["status"] != "committed":
            rep.check(f"第 {t} 轮提交", False, f"status={rec['status']} reason={rec.get('reason')} error={rec.get('error')}")
            break
        committed_recs.append(rec)
        loss_avg = (rec["loss"]["worker0"] + rec["loss"]["worker1"]) / 2
        loss_series.append(loss_avg)
        pairs = [(s["worker"], s["dim"]) for s in rec["selected"]]
        print(f"  round={rec['round']:2d} step->{rec['step_after']:2d} bytes={rec['bytes_actual']:4d} "
              f"loss_avg={loss_avg:9.4f} selected={pairs}")
        verify_round(rec, w_before, f"round#{t}")

    if len(committed_recs) == args.rounds:
        rep.check("连续轮次全部 committed", len(committed_recs) == args.rounds, f"{len(committed_recs)} 轮")
        rep.check("步号递增到 rounds", httpx.get(f"{coord}/v1/state", timeout=5).json()["step"] == args.rounds)
        first3 = statistics.mean(loss_series[:3])
        last3 = statistics.mean(loss_series[-3:])
        print(f"\n[收敛] 前3轮平均损失={first3:.4f}  后3轮平均损失={last3:.4f}  "
              f"首末={loss_series[0]:.4f} -> {loss_series[-1]:.4f}")
        rep.check("连续训练损失显著下降(后3均值 < 前3均值*0.8)", last3 < first3 * 0.8,
                  f"{last3:.3f} < {first3:.3f}*0.8={first3*0.8:.3f}")
        rep.check("末轮损失 < 首轮损失 * 0.7", loss_series[-1] < loss_series[0] * 0.7,
                  f"{loss_series[-1]:.3f} < {loss_series[0]*0.7:.3f}")

        # 端侧字节计数与协调端台账累计对账
        for wi, wurl in enumerate(wurls):
            ws = httpx.get(f"{wurl}/v1/state", timeout=5).json()
            exp_rx = sum(m["body_bytes"] for r in committed_recs for m in r["messages"]
                         if m["worker"] == wi and m["kind"] == "query")
            exp_tx = sum(m["body_bytes"] for r in committed_recs for m in r["messages"]
                         if m["worker"] == wi and m["kind"] == "report")
            rep.check(f"worker{wi} 接收查询字节与台账一致", ws["rx_bytes"] == exp_rx,
                      f"worker rx={ws['rx_bytes']} ledger={exp_rx}")
            rep.check(f"worker{wi} 回报字节与台账一致", ws["tx_bytes"] == exp_tx,
                      f"worker tx={ws['tx_bytes']} ledger={exp_tx}")

    # 7) 失联故障 → 本轮未完成、状态照旧 → 恢复 → 重试成功
    rep.section("故障演练：worker1 失联 → 失败原子性 → 恢复后重试")
    httpx.post(f"{coord}/v1/control/reset", json={}, timeout=10)
    httpx.post(f"{coord}/v1/config", json={"k": k, "max_payload_bytes": cap}, timeout=5)

    before = httpx.get(f"{coord}/v1/state", timeout=5).json()
    disc = httpx.post(f"{coord}/v1/control/disconnect", json={"worker": 1}, timeout=5).json()
    rep.check("协调端下发 worker1 失联", disc.get("ok") is True, str(disc)[:160])
    ws1_down = httpx.get(f"{wurls[1]}/v1/state", timeout=5).json()
    rep.check("worker1 链路标志 offline=true", ws1_down["offline"] is True)
    ws0_pre = httpx.get(f"{wurls[0]}/v1/state", timeout=5).json()
    ws1_pre = httpx.get(f"{wurls[1]}/v1/state", timeout=5).json()

    fail_rec = httpx.post(f"{coord}/v1/round", timeout=30).json()
    after = httpx.get(f"{coord}/v1/state", timeout=5).json()
    ws0_post = httpx.get(f"{wurls[0]}/v1/state", timeout=5).json()
    ws1_post = httpx.get(f"{wurls[1]}/v1/state", timeout=5).json()

    rep.check("失联轮返回 failed", fail_rec["status"] == "failed", f"status={fail_rec['status']}")
    rep.check("失败原因为一端不可达", fail_rec["reason"] == "worker_unreachable",
              f"reason={fail_rec['reason']} error={fail_rec.get('error')}")
    rep.check("失败定位到 worker=1", (fail_rec.get("error") or {}).get("worker") == 1)
    rep.check("失败轮步号照旧", after["step"] == before["step"] == 0, f"step {before['step']}->{after['step']}")
    rep.check("失败轮权重照旧(全零)", close_vec(after["weights"], before["weights"])
              and all(abs(x) < 1e-15 for x in after["weights"]))
    rep.check("失败轮入选项为空", after["selected_last"] == [])
    rep.check("失败轮残量照旧(两端残量范数=0)",
              ws0_post["residual_norm"] == 0.0 and ws1_post["residual_norm"] == 0.0,
              f"w0r={ws0_post['residual_norm']} w1r={ws1_post['residual_norm']}")
    rep.check("失联 worker1 未处理查询(rx=0, rounds=0)",
              ws1_post["rx_bytes"] == ws1_pre["rx_bytes"] == 0 and ws1_post["rounds_served"] == 0,
              f"rx={ws1_post['rx_bytes']} rounds={ws1_post['rounds_served']}")
    rep.check("可达 worker0 仍完成了本端交换并被如实记账",
              ws0_post["rx_bytes"] > ws0_pre["rx_bytes"] and fail_rec["bytes_actual"] > 0,
              f"w0 rx {ws0_pre['rx_bytes']}->{ws0_post['rx_bytes']}; 失败轮实际字节={fail_rec['bytes_actual']}")
    rep.check("失败轮实际通信也未超上限", fail_rec["bytes_actual"] <= cap,
              f"actual={fail_rec['bytes_actual']} cap={cap}")
    print(f"  失败轮台账: {[(m['worker'], m['kind'], m['body_bytes'], m.get('http_status')) for m in fail_rec['messages']]}")
    print(f"  失败轮实际通信量 = {fail_rec['bytes_actual']} B（计划预算 {fail_rec['bytes_planned']} B）")

    # 恢复并重试
    recn = httpx.post(f"{coord}/v1/control/reconnect", json={"worker": 1}, timeout=5).json()
    rep.check("worker1 恢复链路", recn.get("ok") is True and recn.get("link") == "up", str(recn)[:160])
    ws1_up = httpx.get(f"{wurls[1]}/v1/state", timeout=5).json()
    rep.check("worker1 offline=false", ws1_up["offline"] is False)

    retry = httpx.post(f"{coord}/v1/round", timeout=30).json()
    rep.check("恢复后重试轮 committed", retry["status"] == "committed",
              f"status={retry['status']} reason={retry.get('reason')}")
    st_retry = httpx.get(f"{coord}/v1/state", timeout=5).json()
    rep.check("重试后步号推进到 1", st_retry["step"] == 1, f"step={st_retry['step']}")
    rep.check("重试轮入选 K 项", len(retry["selected"]) == k)
    w0 = [0.0] * 64
    c0 = httpx.post(f"{wurls[0]}/v1/debug/candidate", json={"weights": w0}, timeout=5).json()
    c1 = httpx.post(f"{wurls[1]}/v1/debug/candidate", json={"weights": w0}, timeout=5).json()
    brute = brute_topk_pairs([c0["candidate"], c1["candidate"]], k)
    got = [(s["worker"], s["dim"]) for s in retry["selected"]]
    rep.check("重试轮选择与暴力 Top-K 一致", got == brute, f"service={got} brute={brute}")
    rep.check("重试轮字节 ≤ 上限且 < 完整梯度",
              retry["bytes_actual"] <= cap < est["full_gradient_report_bytes_both"]
              and retry["bytes_actual"] < est["full_gradient_report_bytes_both"],
              f"bytes={retry['bytes_actual']} cap={cap} full={est['full_gradient_report_bytes_both']}")

    for t in range(3):
        st = httpx.get(f"{coord}/v1/state", timeout=5).json()
        rec = httpx.post(f"{coord}/v1/round", timeout=30).json()
        rep.check(f"恢复后连续第 {t+1} 轮提交", rec["status"] == "committed",
                  f"status={rec['status']} reason={rec.get('reason')}")
        if rec["status"] == "committed":
            verify_round(rec, st["weights"], f"recovery-round#{t}")

    # 7b) 训练中途失联：此时步号非 0，上一轮入选 ack 还搭在本轮查询里，
    #     最能检验“失败原子性 + ack 幂等重放 + 残量不错位”。
    rep.section("故障演练 2：训练中途 worker0 失联（带历史 ack 的失败与重试）")
    mid_before = httpx.get(f"{coord}/v1/state", timeout=5).json()
    w_mid = mid_before["weights"]
    step_mid = mid_before["step"]
    rnorm_pre = {
        i: httpx.get(f"{wurls[i]}/v1/state", timeout=5).json()["residual_norm"]
        for i in (0, 1)
    }
    d0 = httpx.post(f"{coord}/v1/control/disconnect", json={"worker": 0}, timeout=5).json()
    rep.check("协调端下发 worker0 失联", d0.get("ok") is True, str(d0)[:120])

    mid_fail = httpx.post(f"{coord}/v1/round", timeout=30).json()
    mid_after = httpx.get(f"{coord}/v1/state", timeout=5).json()
    rnorm_post_fail = {
        i: httpx.get(f"{wurls[i]}/v1/state", timeout=5).json()["residual_norm"]
        for i in (0, 1)
    }
    rep.check("中途失联轮返回 failed",
              mid_fail["status"] == "failed" and mid_fail["reason"] == "worker_unreachable",
              f"{mid_fail['status']}/{mid_fail.get('reason')}")
    rep.check("失败定位到 worker=0", (mid_fail.get("error") or {}).get("worker") == 0)
    rep.check("中途失败步号照旧", mid_after["step"] == step_mid,
              f"{step_mid} -> {mid_after['step']}")
    rep.check("中途失败权重照旧", close_vec(mid_after["weights"], w_mid))
    rep.check("中途失败两端残量范数照旧", rnorm_post_fail == rnorm_pre,
              f"pre={rnorm_pre} post={rnorm_post_fail}")
    rep.check("失败轮只与 worker0 发生了交换（它在调用顺序中先被拒绝）",
              all(m["worker"] == 0 for m in mid_fail["messages"]),
              str([(m["worker"], m["kind"], m["body_bytes"], m.get("http_status"))
                   for m in mid_fail["messages"]]))
    rep.check("中途失败实际字节未超上限", mid_fail["bytes_actual"] <= cap,
              f"actual={mid_fail['bytes_actual']} cap={cap}")
    print(f"  中途失败轮实际通信量 = {mid_fail['bytes_actual']} B")

    rec0 = httpx.post(f"{coord}/v1/control/reconnect", json={"worker": 0}, timeout=5).json()
    rep.check("worker0 恢复链路", rec0.get("ok") is True and rec0.get("link") == "up")
    mid_retry = httpx.post(f"{coord}/v1/round", timeout=30).json()
    rep.check("中途故障恢复后重试 committed", mid_retry["status"] == "committed",
              f"{mid_retry['status']}/{mid_retry.get('reason')}")
    st_mid = httpx.get(f"{coord}/v1/state", timeout=5).json()
    rep.check("重试后步号在原步号上 +1", st_mid["step"] == step_mid + 1,
              f"{step_mid} -> {st_mid['step']}")
    # 用失败前捕获的同一组权重做独立暴力校验（失败未改权重，重试复用之）
    verify_round(mid_retry, w_mid, "mid-retry")

    # 8) 汇总
    print(f"\n{'='*78}\n自测结果：{rep.passed} 通过 / {rep.failed} 失败")
    if rep.failed == 0:
        print("ALL SELFTEST CHECKS PASSED ✅")
        print("\n实测关键数字：")
        print(f"  - K={k} 单轮稀疏交换实际净荷 ≈ {committed_recs[0]['bytes_actual'] if committed_recs else '?'} B（首轮）"
              f"/ {est['sparse_round_bytes_steady']} B（稳态预算）")
        print(f"  - 两端完整梯度回报基线 = {est['full_gradient_report_bytes_both']} B；"
              f"本次上限 cap={cap} B")
        print(f"  - 首轮梯度范数比 worker0/worker1 = {ratio:.2f}")
        print(f"  - 连续 {args.rounds} 轮平均损失 {loss_series[0]:.3f} -> {loss_series[-1]:.3f}")
        return 0
    print("SELFTEST FAILED ❌")
    return 1


if __name__ == "__main__":
    sys.exit(main())
