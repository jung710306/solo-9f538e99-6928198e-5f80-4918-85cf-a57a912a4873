#!/usr/bin/env python3
"""app.core 的单元测试：协议编解码/字节尺寸、全局 Top-K 与 tie-break、
本地截断合并的等价性、残量状态机递推与幂等。

直接运行：python tests/test_core.py
或：      pytest -q tests
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core import (  # noqa: E402
    ACK_NONE,
    DIMS,
    StaleQueryError,
    WorkerCompressor,
    brute_force_global_topk,
    decode_query,
    decode_report,
    encode_query,
    encode_report,
    local_topk,
    merge_global_topk,
    query_size,
    report_size,
    round_byte_estimate,
    selection_key,
)


def test_codec_roundtrip_and_sizes() -> None:
    w = np.linspace(-1.0, 1.0, DIMS)
    q = encode_query(round_id=7, ack_round=6, k=4, dims=DIMS, weights=w, ack_dims=[0, 63])
    assert len(q) == query_size(DIMS, 2) == 18 + 512 + 4
    qf = decode_query(q)
    assert qf.round_id == 7 and qf.ack_round == 6 and qf.k == 4 and qf.dims == 64
    assert qf.ack_dims == (0, 63)
    assert np.allclose(qf.weights, w)

    q0 = encode_query(round_id=0, ack_round=ACK_NONE, k=4, dims=DIMS,
                      weights=np.zeros(DIMS), ack_dims=[])
    assert len(q0) == 530

    items = [(3, 1.25), (63, -2.5)]
    r = encode_report(round_id=7, worker_id=1, loss=0.5, items=items)
    assert len(r) == report_size(2) == 19 + 20
    rf = decode_report(r)
    assert rf.round_id == 7 and rf.worker_id == 1 and rf.loss == 0.5
    assert rf.items == ((3, 1.25), (63, -2.5))
    assert report_size(4) == 59
    print("ok test_codec_roundtrip_and_sizes")


def test_tie_break_ordering() -> None:
    # 三个 |v| 相等的条目：排序键应为 (进程号升序, 维号升序)
    pool = [(1, 0, 1.0), (0, 5, -1.0), (0, 2, 1.0)]
    pool.sort(key=lambda e: selection_key(e[0], e[1], e[2]))
    assert [(w, d) for w, d, _ in pool] == [(0, 2), (0, 5), (1, 0)]

    reps = [(0, [(5, -1.0), (2, 1.0)]), (1, [(0, 1.0)])]
    sel = merge_global_topk(reps, 2)
    assert [(s.worker, s.dim) for s in sel] == [(0, 2), (0, 5)]
    assert [s.rank for s in sel] == [0, 1]
    print("ok test_tie_break_ordering")


def test_local_topk_merge_equals_bruteforce() -> None:
    rng = np.random.default_rng(42)
    for trial in range(300):
        cands = [rng.normal(0.0, 1.0, DIMS) for _ in range(2)]
        if trial % 4 == 0:  # 刻意制造大量同值/零值
            cands[0][:12] = 0.7
            cands[1][:12] = -0.7
        k = int(rng.integers(1, 30))
        reps = [(w, local_topk(c, k)) for w, c in enumerate(cands)]
        got = [(s.worker, s.dim) for s in merge_global_topk(reps, k)]
        exp = [(s.worker, s.dim) for s in brute_force_global_topk(cands, k)]
        assert got == exp, (trial, k, got, exp)
    # K 超过单端维度时每端回传全部 64 项，全局仍取前 K
    cands = [rng.normal(0, 1, DIMS) for _ in range(2)]
    got = [(s.worker, s.dim) for s in merge_global_topk(
        [(w, local_topk(c, 100)) for w, c in enumerate(cands)], 100)]
    exp = [(s.worker, s.dim) for s in brute_force_global_topk(cands, 100)]
    assert got == exp
    print("ok test_local_topk_merge_equals_bruteforce (300 trials)")


def _toy_compressors() -> tuple[WorkerCompressor, WorkerCompressor]:
    # d=4、n=4、X=I：梯度可手算 g = -y/4（w=0 时）
    x = np.eye(4)
    y0 = np.array([4.0, 0.0, 0.0, 0.0])
    y1 = np.array([0.0, 2.0, 0.0, 0.0])
    return WorkerCompressor(0, x, y0, dims=4), WorkerCompressor(1, x, y1, dims=4)


def test_residual_carry_and_clear() -> None:
    c0, c1 = _toy_compressors()
    z = np.zeros(4)

    # 第 0 轮：c0=g0=[-1,0,0,0]，c1=g1=[0,-0.5,0,0]
    items0, loss0, cand0 = c0.serve_query(round_id=0, ack_round=ACK_NONE, ack_dims=[], k=1, weights=z)
    assert np.allclose(cand0, [-1.0, 0, 0, 0])
    assert items0 == [(0, -1.0)]
    items1, _, cand1 = c1.serve_query(round_id=0, ack_round=ACK_NONE, ack_dims=[], k=1, weights=z)
    assert np.allclose(cand1, [0.0, -0.5, 0, 0])
    assert items1 == [(1, -0.5)]

    # 全局 K=1 选 (worker0,dim0)；协调端把 ack=[0] 搭在第 1 轮查询里
    w1 = np.array([0.5, 0.0, 0.0, 0.0])  # lr=1, g_bar[0]=-0.5 -> w[0]=+0.5
    items0r1, _, cand0r1 = c0.serve_query(
        round_id=1, ack_round=0, ack_dims=[0], k=1, weights=w1)
    # ack 应用后残量 = c0 且入选维清零 => 全 0
    assert np.allclose(c0.residual, np.zeros(4)), c0.residual
    assert c0.applied_ack_round == 0
    # 第 1 轮在 w1 处新鲜梯度 = [-0.875,0,0,0]，候选即该梯度（残量已清零）
    assert np.allclose(cand0r1, [-0.875, 0, 0, 0]), cand0r1
    assert items0r1 == [(0, -0.875)]

    # worker1 第 0 轮在全局 K=1 中没有任何条目入选（ack 维表为空）：
    # 空 ack 表示“没有分量被发送/清零”，整份第 0 轮候选原样留作残量。
    items1r1, _, cand1r1 = c1.serve_query(
        round_id=1, ack_round=0, ack_dims=[], k=1, weights=w1)
    assert np.allclose(c1.residual, cand1), c1.residual          # [0,-0.5,0,0] 被携带
    assert np.allclose(c1.residual, [0.0, -0.5, 0.0, 0.0])
    # 第 1 轮候选 = w1 处新鲜梯度 [0.125,-0.5,0,0] + 残量 [0,-0.5,0,0]
    assert np.allclose(cand1r1, [0.125, -1.0, 0.0, 0.0]), cand1r1
    assert items1r1 == [(1, -1.0)]  # 本地 Top1 已变为累积后的 dim1

    # 第 2 轮查询携带“第 1 轮本端无入选”的空 ack：worker0 上一轮候选整体留作残量
    c0.serve_query(round_id=2, ack_round=1, ack_dims=[], k=1, weights=w1)
    assert np.allclose(c0.residual, [-0.875, 0, 0, 0]), c0.residual
    # 重复送达同一 ack 必须幂等，不改变残量
    c0._apply_ack(1, [])
    assert np.allclose(c0.residual, [-0.875, 0, 0, 0])
    assert c0.applied_ack_round == 1

    # 重置后残量与计数归零、链路恢复
    c0.offline = True
    c0.reset_state()
    assert np.allclose(c0.residual, np.zeros(4)) and c0.offline is False
    assert c0.rounds_served == 0 and c0.rx_bytes == 0
    print("ok test_residual_carry_and_clear")


def test_byte_budget_story_k4() -> None:
    est = round_byte_estimate(4)
    assert est["query_bytes_worker0"] == 530
    assert est["report_bytes_worker0"] == 59
    assert est["sparse_round_bytes_planned"] == 1178       # 首轮无 ack
    assert est["sparse_round_bytes_steady"] == 1186       # 稳态 ack 总量=K
    assert est["full_gradient_report_bytes_both"] == 1318  # 2 * 659
    assert est["cap_recommended"] == 1250
    assert est["cap_recommended"] < est["full_gradient_report_bytes_both"]
    # K 越大回报越接近完整梯度；K=128 时每端回传全部 64 项
    est128 = round_byte_estimate(128)
    assert est128["local_items_per_worker"] == 64
    assert est128["report_bytes_worker0"] == report_size(64) == 659
    assert est128["full_gradient_report_bytes_both"] == 1318
    # 稳态查询含上一轮 ack 维表（总量 K=128 个 u16）：查询合计 2*530+2*128
    assert est128["sparse_round_bytes_steady"] == 2 * 530 + 2 * 128 + 2 * 659
    print("ok test_byte_budget_story_k4", {k: est[k] for k in (
        "sparse_round_bytes_planned", "sparse_round_bytes_steady",
        "full_gradient_report_bytes_both", "cap_recommended")})


def test_stale_round_rejected_and_candidate_preserved() -> None:
    # 场景：原查询超时后重试轮与下一轮已提交，迟到的原查询（更小轮号）必须被
    # 拒绝；残量、待确认候选、最新轮号全部不变，最新轮号不回退。
    c0, _ = _toy_compressors()
    z = np.zeros(4)
    w1 = np.array([0.5, 0.0, 0.0, 0.0])

    # 第 0 轮（epoch=0）
    c0.serve_query(round_id=0, ack_round=ACK_NONE, ack_dims=[], k=1, weights=z, epoch=0)
    # 同轮重试（允许换 K）：幂等接受，最新轮号仍为 0，梯度再算一次
    c0.serve_query(round_id=0, ack_round=ACK_NONE, ack_dims=[], k=2, weights=z, epoch=0)
    assert c0.latest_round == 0 and c0.rounds_served == 2 and c0.gradient_computes == 2
    pending_after_retry = c0._pending_candidate.copy()

    # 第 1 轮查询带来第 0 轮 ack=[0]，残量推进、最新轮号升到 1
    c0.serve_query(round_id=1, ack_round=0, ack_dims=[0], k=1, weights=w1, epoch=0)
    assert c0.latest_round == 1 and c0.applied_ack_round == 0 and c0.ack_applied_count == 1
    residual_after_r1 = c0.residual.copy()
    pending_after_r1 = c0._pending_candidate.copy()

    # 迟到的第 0 轮原查询此时才送达：必须拒绝，状态逐项不变
    try:
        c0.serve_query(round_id=0, ack_round=ACK_NONE, ack_dims=[], k=1, weights=z, epoch=0)
        raise AssertionError("迟到的旧轮号查询应当抛 StaleQueryError")
    except StaleQueryError as exc:
        assert exc.kind == "stale_round" and exc.round_id == 0 and exc.latest_round == 1
    assert c0.latest_round == 1
    assert np.allclose(c0.residual, residual_after_r1)
    assert np.allclose(c0._pending_candidate, pending_after_r1)
    assert c0.applied_ack_round == 0 and c0.ack_applied_count == 1
    assert c0.rounds_served == 3  # 拒绝不计入服务轮数
    # 重试时缓存的候选未被迟到查询顶掉
    assert not np.allclose(pending_after_r1, pending_after_retry)

    # 同轮 ack 重放（第 1 轮再试一次，携带相同 ack）：只结算一次
    c0.serve_query(round_id=1, ack_round=0, ack_dims=[0], k=2, weights=w1, epoch=0)
    assert c0.ack_applied_count == 1 and c0.applied_ack_round == 0
    assert c0.latest_round == 1
    print("ok test_stale_round_rejected_and_candidate_preserved")


def test_stale_epoch_rejected_even_with_larger_round() -> None:
    # 场景：reset 之后，旧训练的查询即使轮号更大也必须拒绝；
    # 新训练从轮号 0 重新开始，最新轮号不允许被旧查询带大/回退。
    c0, _ = _toy_compressors()
    z = np.zeros(4)
    c0.serve_query(round_id=0, ack_round=ACK_NONE, ack_dims=[], k=1, weights=z, epoch=0)
    c0.serve_query(round_id=1, ack_round=0, ack_dims=[0], k=1, weights=z, epoch=0)
    assert c0.epoch == 0 and c0.latest_round == 1

    # 协调端 reset：推进到 epoch=1，状态清零
    c0.reset_state(epoch=1)
    assert c0.epoch == 1 and c0.latest_round == -1
    assert np.allclose(c0.residual, np.zeros(4)) and c0.rounds_served == 0

    # 旧训练（epoch=0）的迟到查询，轮号 5 比当前最新轮号大，仍然拒绝
    try:
        c0.serve_query(round_id=5, ack_round=4, ack_dims=[], k=1, weights=z, epoch=0)
        raise AssertionError("旧 epoch 的查询即使轮号更大也应拒绝")
    except StaleQueryError as exc:
        assert exc.kind == "stale_epoch" and exc.round_id == 5 and exc.latest_epoch == 1
    assert c0.latest_round == -1 and c0.rounds_served == 0
    assert np.allclose(c0.residual, np.zeros(4))

    # 本端单独 reset（不带 epoch）时代号自增，旧查询同样失效
    c0.reset_state()
    assert c0.epoch == 2 and c0.latest_round == -1
    try:
        c0.serve_query(round_id=0, ack_round=ACK_NONE, ack_dims=[], k=1, weights=z, epoch=1)
        raise AssertionError("自增 epoch 后旧代号查询应拒绝")
    except StaleQueryError as exc:
        assert exc.kind == "stale_epoch"

    # 新代号的正常轮次可继续
    c0.serve_query(round_id=0, ack_round=ACK_NONE, ack_dims=[], k=1, weights=z, epoch=2)
    assert c0.latest_round == 0 and c0.rounds_served == 1
    print("ok test_stale_epoch_rejected_even_with_larger_round")


def test_same_round_k_change_retry_and_ack_once() -> None:
    # 场景：同一步超时后改 K 重试，卡端按新 K 回报；实际梯度计算次数如实增加，
    # 上一轮 ack 只结算一次，残量不重复推进。
    c0, c1 = _toy_compressors()
    z = np.zeros(4)
    # 第 0 轮：c0 候选 [-1,0,0,0]，c1 候选 [0,-0.5,0,0]；全局 K=1 选 (0,0)
    items_k1, _, cand0 = c0.serve_query(
        round_id=0, ack_round=ACK_NONE, ack_dims=[], k=1, weights=z, epoch=0)
    c1.serve_query(round_id=0, ack_round=ACK_NONE, ack_dims=[], k=1, weights=z, epoch=0)
    assert len(items_k1) == 1 and items_k1[0][0] == 0
    # 第 1 轮先以 K=1 处理（c0 的 ack=[0]，入选维清零 => 残量为全 0），
    # 随后协调端改 K=3 重试同一轮
    c0.serve_query(round_id=1, ack_round=0, ack_dims=[0], k=1, weights=z, epoch=0)
    items_k3, _, _ = c0.serve_query(
        round_id=1, ack_round=0, ack_dims=[0], k=3, weights=z, epoch=0)
    assert len(items_k3) == 3                       # 按新 K 回报
    assert c0.gradient_computes == 3                # 三次真实计算
    assert c0.ack_applied_count == 1                # ack 只结算一次
    assert c0.latest_round == 1 and c0.rounds_served == 3
    # 残量只由第一次 ack 应用决定（dim0 清零），重试不重复推进
    assert np.allclose(c0.residual, np.zeros(4))

    # c1 在第 0 轮无入选维：空 ack 把整份候选留作残量，重放空 ack 也只结算一次
    c1.serve_query(round_id=1, ack_round=0, ack_dims=[], k=1, weights=z, epoch=0)
    r_before = c1.residual.copy()
    c1.serve_query(round_id=1, ack_round=0, ack_dims=[], k=2, weights=z, epoch=0)
    assert c1.ack_applied_count == 1 and np.allclose(c1.residual, r_before)
    print("ok test_same_round_k_change_retry_and_ack_once")


def _run_all() -> int:
    tests = [(name, fn) for name, fn in sorted(globals().items())
              if name.startswith("test_") and callable(fn)]
    failures = 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAILED {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} 单元测试通过")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
