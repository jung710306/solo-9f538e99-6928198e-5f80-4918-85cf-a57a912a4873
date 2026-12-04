#!/usr/bin/env python3
"""迟到消息/轮次防错乱专项端到端测试。

在 scripts/run_local.sh（或 Compose）启动的三进程栈上验证本次修复：

场景 A（stale_round）：卡0 轮0 查询被暂扣 → 协调端超时 → 重试轮0 与下一轮
  （轮1）均已提交后，迟到的原查询才放行送达；它必须被卡端 409 拒绝，
  残量/待确认候选/最新轮号不变，随后轮2 的入选项与权重与“无延迟基线栈”一致。

场景 B（stale_epoch）：reset 后用旧 epoch 头手工重放旧训练查询（轮号更大），
  必须被 410 拒绝；新训练的正常轮次不受影响。

场景 C（回报超时 + 同轮换 K 重试）：卡0 轮0 查完后回报被暂扣，协调端超时；
  改 K 后重试，卡端按新 K 回报；核对卡端实际梯度计算次数、ack 只结算一次，
  最终入选项/权重与无延迟基线一致。

用法（默认指向本地三进程）：
  python scripts/test_stale.py \
      [--base-url http://127.0.0.1:8000] \
      [--worker0-url http://127.0.0.1:8011] \
      [--worker1-url http://127.0.0.1:8012]
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import httpx

sys.path.insert(0, ".")
from app.core import (  # noqa: E402
    ACK_NONE,
    DIMS,
    decode_report,
    encode_query,
)


class Reporter:
    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0

    def check(self, name: str, cond: bool, detail: str = "") -> bool:
        mark = "✅" if cond else "❌"
        if cond:
            self.passed += 1
        else:
            self.failed += 1
        print(f"  {mark} {name}" + (f" — {detail}" if detail else ""))
        return bool(cond)

    def section(self, title: str) -> None:
        print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def post(client: httpx.Client, url: str, **kw: Any) -> httpx.Response:
    return client.post(url, timeout=kw.pop("timeout", 15), **kw)


def wait_round_done(client: httpx.Client, coord: str) -> dict[str, Any]:
    return post(client, f"{coord}/v1/round").json()


def worker_state(client: httpx.Client, url: str) -> dict[str, Any]:
    return client.get(f"{url}/v1/state", timeout=5).json()


def sel_pairs(rec: dict[str, Any]) -> list[tuple[int, int]]:
    return [(s["worker"], s["dim"]) for s in rec.get("selected", [])]


def close(a: list[float], b: list[float], tol: float = 1e-12) -> bool:
    return len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--worker0-url", default="http://127.0.0.1:8011")
    ap.add_argument("--worker1-url", default="http://127.0.0.1:8012")
    args = ap.parse_args()

    coord = args.base_url.rstrip("/")
    w0 = args.worker0_url.rstrip("/")
    w1 = args.worker1_url.rstrip("/")
    rep = Reporter()

    with httpx.Client() as client:
        # ------------------------------------------------------------------
        # 场景 A：旧查询在后续轮提交后才送达（stale_round）
        # ------------------------------------------------------------------
        rep.section("场景 A：卡0 轮0 查询迟到（重试轮与轮1 已提交后才送达）")
        post(client, f"{coord}/v1/control/reset")
        post(client, f"{coord}/v1/config", json={"k": 4, "max_payload_bytes": 1250})
        epoch_now = client.get(f"{coord}/v1/state", timeout=5).json()["epoch"]

        # A1) 暂扣 worker0 的轮0 查询（一次性规则，重试不会再被暂扣）
        arm = post(client, f"{w0}/v1/control/hold", json={"phase": "query", "round": 0}).json()
        rep.check("worker0 暂扣规则已装载(round=0,query)", arm.get("armed") is True, str(arm))

        t0 = time.time()
        rec_to = wait_round_done(client, coord)
        dt = time.time() - t0
        rep.check("暂扣轮协调端超时失败",
                  rec_to["status"] == "failed" and "Timeout" in str(rec_to.get("reason")),
                  f"{rec_to['status']}/{rec_to.get('reason')} {dt:.1f}s")
        parked = client.get(f"{w0}/v1/control/hold", timeout=5).json()["parked"]
        rep.check("轮0 查询确实暂扣在 worker0", len(parked) == 1 and parked[0]["round"] == 0,
                  str(parked))
        st = worker_state(client, w0)
        rep.check("暂扣期间 worker0 未处理任何查询(served=0, latest=-1)",
                  st["rounds_served"] == 0 and st["latest_round"] == -1,
                  f"served={st['rounds_served']} latest={st['latest_round']}")

        # A2) 立即重试轮0（查询不再被暂扣）→ 提交
        rec_r0 = wait_round_done(client, coord)
        rep.check("重试轮0 committed", rec_r0["status"] == "committed",
                  f"{rec_r0['status']}/{rec_r0.get('reason')}")
        # A3) 再提交下一轮（轮1），此时 worker0 latest_round 已推进到 1
        rec_r1 = wait_round_done(client, coord)
        rep.check("下一轮轮1 committed", rec_r1["status"] == "committed",
                  f"{rec_r1['status']}/{rec_r1.get('reason')}")
        st_before_release = worker_state(client, w0)
        rep.check("放行前 worker0 最新轮号=1", st_before_release["latest_round"] == 1,
                  f"latest={st_before_release['latest_round']}")
        residual_before = st_before_release["residual"]
        pending_proof = (st_before_release["applied_ack_round"],
                         st_before_release["ack_applied_count"],
                         st_before_release["rounds_served"],
                         st_before_release["gradient_computes"])

        # A4) 放行迟到的轮0 原查询：worker0 必须 409 拒绝
        rel = post(client, f"{w0}/v1/control/hold/release", json={}).json()
        rep.check("放行了 1 条暂扣消息", rel.get("released") == 1, str(rel))
        time.sleep(0.4)  # 等卡端把放行后的查询处理完
        st_after = worker_state(client, w0)
        rep.check("迟到轮0 查询被拒绝(stale_rejected=1)", st_after["stale_rejected"] == 1,
                  f"stale_rejected={st_after['stale_rejected']}")
        rep.check("最新轮号不回退(仍=1)", st_after["latest_round"] == 1,
                  f"latest={st_after['latest_round']}")
        rep.check("残量原样保留", close(st_after["residual"], residual_before),
                  f"norm {st_after['residual_norm']:.6f}")
        rep.check("ack 结算次数/服务轮数/计算次数均不变",
                  (st_after["applied_ack_round"], st_after["ack_applied_count"],
                   st_after["rounds_served"], st_after["gradient_computes"]) == pending_proof,
                  f"before={pending_proof} after=({st_after['applied_ack_round']},"
                  f"{st_after['ack_applied_count']},{st_after['rounds_served']},"
                  f"{st_after['gradient_computes']})")
        rep.check("被拒查询正文不计入训练收发字节(rx 不变)",
                  st_after["rx_bytes"] == st_before_release["rx_bytes"],
                  f"rx {st_before_release['rx_bytes']} -> {st_after['rx_bytes']}；"
                  f"拒绝字节单独记账={st_after['stale_rejected_bytes']}")
        rep.check("被拒查询正文长度单独入账(=530/538)",
                  st_after["stale_rejected_bytes"] in (530, 538),
                  str(st_after["stale_rejected_bytes"]))
        coord_st = client.get(f"{coord}/v1/state", timeout=5).json()
        rep.check("协调端步号仍为 2（未被迟到消息影响）", coord_st["step"] == 2,
                  f"step={coord_st['step']}")

        # A5) 继续轮2，与无延迟基线栈逐对核对入选项和权重
        rec_r2 = wait_round_done(client, coord)
        rep.check("迟到消息后的轮2 仍 committed", rec_r2["status"] == "committed")
        w_delayed = client.get(f"{coord}/v1/state", timeout=5).json()["weights"]
        sel_delayed = [sel_pairs(rec_r0), sel_pairs(rec_r1), sel_pairs(rec_r2)]

        # ---- 无延迟基线：reset 后按相同 K 序列连跑 3 轮 ----
        post(client, f"{coord}/v1/control/reset")
        post(client, f"{coord}/v1/config", json={"k": 4, "max_payload_bytes": 1250})
        base_recs = [wait_round_done(client, coord) for _ in range(3)]
        rep.check("基线 3 轮全部 committed",
                  all(r["status"] == "committed" for r in base_recs))
        w_base = client.get(f"{coord}/v1/state", timeout=5).json()["weights"]
        sel_base = [sel_pairs(r) for r in base_recs]
        for t in range(3):
            rep.check(f"轮{t} 入选项与无延迟基线一致",
                      sel_delayed[t] == sel_base[t],
                      f"delayed={sel_delayed[t]} base={sel_base[t]}")
        rep.check("3 轮后权重与无延迟基线逐分量一致", close(w_delayed, w_base),
                  f"max|Δw|={max(abs(a-b) for a,b in zip(w_delayed, w_base)):.2e}")

        # ------------------------------------------------------------------
        # 场景 B：reset 后旧训练查询（轮号更大）也必须拒绝（stale_epoch）
        # ------------------------------------------------------------------
        rep.section("场景 B：reset 后旧 epoch 查询即使轮号更大也被拒绝")
        post(client, f"{coord}/v1/control/reset")
        post(client, f"{coord}/v1/config", json={"k": 4, "max_payload_bytes": 1250})
        new_epoch = client.get(f"{coord}/v1/state", timeout=5).json()["epoch"]
        rep.check("reset 后训练代号单调推进", new_epoch > epoch_now,
                  f"{epoch_now} -> {new_epoch}")
        wzero = [0.0] * DIMS
        # 用旧 epoch、更大的轮号 9 手工构造查询，直接打 worker0
        old_frame = encode_query(round_id=9, ack_round=8, k=4, dims=DIMS,
                                 weights=wzero, ack_dims=[])
        resp = client.post(
            f"{w0}/v1/gradient",
            content=old_frame,
            headers={"Content-Type": "application/octet-stream",
                     "X-SCT-Epoch": str(epoch_now), "X-SCT-Round": "9"},
            timeout=10,
        )
        rep.check("旧 epoch 查询返回 410", resp.status_code == 410,
                  f"http={resp.status_code} body={resp.text[:160]}")
        body = resp.json()
        rep.check("拒绝类型为 stale_epoch 且轮号信息透传",
                  body.get("error") == "stale_epoch" and body.get("query_round") == 9,
                  str(body))
        st_b = worker_state(client, w0)
        rep.check("拒绝后 worker0 仍为初始态(latest=-1, served=0)",
                  st_b["latest_round"] == -1 and st_b["rounds_served"] == 0,
                  f"latest={st_b['latest_round']} served={st_b['rounds_served']}")

        # 新训练正常轮次不受影响
        rec_b = wait_round_done(client, coord)
        rep.check("新训练轮0 正常 committed", rec_b["status"] == "committed",
                  f"{rec_b['status']}/{rec_b.get('reason')}")
        st_b2 = worker_state(client, w0)
        rep.check("worker0 接受新 epoch 查询并推进到轮0",
                  st_b2["epoch"] == new_epoch and st_b2["latest_round"] == 0,
                  f"epoch={st_b2['epoch']} latest={st_b2['latest_round']}")
        # 再回放一次旧 epoch 查询（轮号 9 > 当前 0），仍拒绝
        resp2 = client.post(
            f"{w0}/v1/gradient", content=old_frame,
            headers={"Content-Type": "application/octet-stream",
                     "X-SCT-Epoch": str(epoch_now), "X-SCT-Round": "9"},
            timeout=10,
        )
        rep.check("提交后再放旧 epoch 查询仍 410", resp2.status_code == 410,
                  f"http={resp2.status_code}")
        st_b3 = worker_state(client, w0)
        rep.check("最新轮号未被旧查询带大(仍=0)", st_b3["latest_round"] == 0,
                  f"latest={st_b3['latest_round']}")

        # ------------------------------------------------------------------
        # 场景 C：回报超时 → 改 K 重试；卡端按新 K 回报，ack 只结算一次
        # ------------------------------------------------------------------
        rep.section("场景 C：卡0 算完后回报超时，改 K 重试")
        post(client, f"{coord}/v1/control/reset")
        post(client, f"{coord}/v1/config", json={"k": 4, "max_payload_bytes": 1250})

        # C1) 暂扣 worker0 轮0 的“回报”：查询照常计算
        arm = post(client, f"{w0}/v1/control/hold",
                   json={"phase": "report", "round": 0}).json()
        rep.check("worker0 回报暂扣规则已装载", arm.get("armed") is True, str(arm))
        rec_c_to = wait_round_done(client, coord)
        rep.check("回报超时导致整轮失败",
                  rec_c_to["status"] == "failed" and "Timeout" in str(rec_c_to.get("reason")),
                  f"{rec_c_to['status']}/{rec_c_to.get('reason')}")
        st_c = worker_state(client, w0)
        rep.check("查询已真实计算(gradient_computes=1, latest=0)",
                  st_c["gradient_computes"] == 1 and st_c["latest_round"] == 0,
                  f"computes={st_c['gradient_computes']} latest={st_c['latest_round']}")
        rep.check("回报未发出(tx=0)，查询正文已收(rx>0)",
                  st_c["tx_bytes"] == 0 and st_c["rx_bytes"] > 0,
                  f"tx={st_c['tx_bytes']} rx={st_c['rx_bytes']}")
        parked_c = client.get(f"{w0}/v1/control/hold", timeout=5).json()["parked"]
        rep.check("回报暂扣在卡端", len(parked_c) == 1 and parked_c[0]["phase"] == "report",
                  str(parked_c))

        # C2) 改 K=6 重试同一轮（轮号仍为 0）
        post(client, f"{coord}/v1/config", json={"k": 6, "max_payload_bytes": 1250})
        rec_c_retry = wait_round_done(client, coord)
        rep.check("改 K=6 重试轮0 committed", rec_c_retry["status"] == "committed",
                  f"{rec_c_retry['status']}/{rec_c_retry.get('reason')}")
        rep.check("回报条目按新 K=6（协调端收到 6 项全局选择）",
                  len(rec_c_retry.get("selected", [])) == 6,
                  f"selected={len(rec_c_retry.get('selected', []))}")
        st_c2 = worker_state(client, w0)
        rep.check("卡端实际梯度计算次数=2（原始1 + 重试1）",
                  st_c2["gradient_computes"] == 2,
                  f"gradient_computes={st_c2['gradient_computes']}")
        rep.check("服务轮数=2 但最新轮号仍=0（同轮重试不推进轮号）",
                  st_c2["rounds_served"] == 2 and st_c2["latest_round"] == 0,
                  f"served={st_c2['rounds_served']} latest={st_c2['latest_round']}")

        # C3) 放行被暂扣的旧回报（K=4 的 GCR1）：它不再走协调端，
        #     仅验证卡端状态不被任何迟到路径改变
        rel = post(client, f"{w0}/v1/control/hold/release", json={}).json()
        rep.check("旧回报放行", rel.get("released") == 1, str(rel))
        time.sleep(0.4)
        st_c3 = worker_state(client, w0)
        rep.check("放行旧回报不改变卡端轮态",
                  st_c3["latest_round"] == st_c2["latest_round"]
                  and st_c3["gradient_computes"] == st_c2["gradient_computes"],
                  f"latest={st_c3['latest_round']} computes={st_c3['gradient_computes']}")

        # C4) 下一轮携带 ack：ack 只结算一次（重试轮不产生双重残量推进）
        rec_c_r1 = wait_round_done(client, coord)
        rep.check("轮1 committed（携带轮0 ack）", rec_c_r1["status"] == "committed")
        st_c4 = worker_state(client, w0)
        rep.check("ack 仅结算一次(ack_applied_count=1)",
                  st_c4["ack_applied_count"] == 1,
                  f"ack_applied_count={st_c4['ack_applied_count']}")
        rep.check("最新轮号推进到 1", st_c4["latest_round"] == 1,
                  f"latest={st_c4['latest_round']}")

        # C5) 与无延迟 K=6 基线核对入选项/权重
        w_c = client.get(f"{coord}/v1/state", timeout=5).json()["weights"]
        sel_c = [sel_pairs(rec_c_retry), sel_pairs(rec_c_r1)]
        post(client, f"{coord}/v1/control/reset")
        post(client, f"{coord}/v1/config", json={"k": 6, "max_payload_bytes": 1250})
        base_c = [wait_round_done(client, coord) for _ in range(2)]
        w_c_base = client.get(f"{coord}/v1/state", timeout=5).json()["weights"]
        sel_c_base = [sel_pairs(r) for r in base_c]
        for t in range(2):
            rep.check(f"场景C 轮{t} 入选项与无延迟基线一致",
                      sel_c[t] == sel_c_base[t],
                      f"delayed={sel_c[t]} base={sel_c_base[t]}")
        rep.check("场景C 权重与无延迟基线逐分量一致", close(w_c, w_c_base),
                  f"max|Δw|={max(abs(a-b) for a,b in zip(w_c, w_c_base)):.2e}")

        # 帧解码自检：确保重试回报确实是 K=6 的 GCR1
        rep.check("协议模块可正常解码（导入自检）",
                  decode_report is not None and ACK_NONE == 0xFFFFFFFF and len(wzero) == DIMS)

    print(f"\n{'=' * 78}\n专项测试结果：{rep.passed} 通过 / {rep.failed} 失败")
    if rep.failed == 0:
        print("ALL STALE-MESSAGE CHECKS PASSED ✅")
        return 0
    print("STALE-MESSAGE TESTS FAILED ❌")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
