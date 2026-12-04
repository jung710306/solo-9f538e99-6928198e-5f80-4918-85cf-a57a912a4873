# 双端 Top-K 稀疏梯度 · 高维传感器标定训练系统

两张“卡”（两个独立 FastAPI + NumPy 进程，Docker Compose 中为 `worker0` / `worker1`
两个容器）各持 **256 条等量的 64 维线性回归样本**，由一个协调端
（`coordinator`）在有限卡间带宽下合训一个 64 维标定权重。每轮在两端全部
`2 × 64 = 128` 个坐标中选绝对值最大的全局 **K** 项（同值按**进程号 → 维号**
排序），未选项按零参与两端平均梯度；每端把未入选分量作为**残量**累积到下一轮；
梯度查询与回报的**实际正文字节**全部计入用户在 `/docs` 填写的通信净荷上限，
超额或一端失联时整轮不提交，步号 / 权重 / 残量全部照旧。

> 结论先行（本机实测，K=4）：单轮稀疏交换实际正文 **1178 B（首轮）/ 1186 B
> （稳态）**，而两端完整梯度回报基线为 **1318 B**；推荐上限 **1250 B < 1318 B**
> 即可完成更新。端到端自测 **206 项断言全部通过**，核心单测 **8/8 通过**；
> 迟到消息专项测试 **47/47 通过**；连续 12 轮平均损失 **84.73 → 36.99**；
> 失败 → 重试、迟到查询/回报、reset 旧训练隔离路径逐项验证通过。

> **v1.1 轮次防错乱修复**：卡 0 查询超时后，重试轮与下一轮均已提交时，迟到的
> 原查询不再能顶掉卡端待确认候选。卡端新增**训练代号 epoch + 最新轮号
> `latest_round` 双守卫**：落后轮号查询返回 `409 stale_round`、reset 后旧训练
> 查询（即使轮号更大）返回 `410 stale_epoch`，拒绝时残量与待确认候选原样保留、
> 最新轮号不回退；同轮重试允许改 K，卡端按新 K 回报且上一轮 ack 只结算一次。
> 详见第 3.7 节与第 4 节实测。

---

## 1. 快速开始（Docker Compose，标准交付方式）

```bash
# 在仓库根目录
docker compose up --build -d

# 等待三个服务健康（约 10~20 秒）
docker compose ps

# 协调端交互式文档（在 /docs 里填 K 与字节上限）
open http://localhost:8000/docs
# 卡片端直连文档（调试/看残量）：
#   worker0 -> http://localhost:8001/docs
#   worker1 -> http://localhost:8002/docs

# 一键端到端自测（在 Compose 网络内跑 scripts/selftest.py）
docker compose --profile test run --rm selftest
```

端口映射：

| 服务 | 容器内端口 | 宿主端口 | 角色 |
|---|---|---|---|
| `coordinator` | 8000 | **8000** | 协调端：`/docs`、配置、轮次编排、状态查询、故障注入 |
| `worker0` | 8000 | **8001** | 卡 0 进程：样本分片 0 + 本端残量 |
| `worker1` | 8000 | **8002** | 卡 1 进程：样本分片 1 + 本端残量 |

停止：`docker compose down`。

### 在 /docs 里完成 K=4 的一次更新

1. 打开 `http://localhost:8000/docs` → `POST /v1/config` → **Try it out**，
   请求体填（页面已带默认值 `k=4`、`max_payload_bytes=1250`，可直接 Execute）：

   ```json
   { "k": 4, "max_payload_bytes": 1250 }
   ```

   返回里同时给出下一轮精确预算与完整梯度基线：
   `sparse_round_bytes_planned=1178`、`sparse_round_bytes_steady=1186`、
   `full_gradient_report_bytes_both=1318`。

2. 调用 `POST /v1/round` 执行一轮。返回 `status="committed"`，
   含 `selected`（4 个全局入选项及 rank）、每条消息的 `body_bytes`、
   `bytes_actual`、两端损失与更新范数。

3. 调 `GET /v1/state` 查看 `step`（已变为 1）、`weights`（64 维新权重）、
   `selected_last`；调 `GET /v1/rounds` 看逐轮台账。

4. 故障演练：`POST /v1/control/disconnect`，body `{"worker": 1}`；
   再 `POST /v1/round` → `status="failed", reason="worker_unreachable"`，
   `GET /v1/state` 可见 `step`/`weights` 未变；`POST /v1/control/reconnect`
   `{"worker": 1}` 后再次 `POST /v1/round` 即成功（失败后再试）。

5. **延迟/迟到消息演练（本地暂扣查询或回报）**——暂扣端点在卡片进程上：

   ```bash
   # 暂扣 worker0 下一条轮 0 的梯度查询（一次性规则，重试不会再被暂扣）
   curl -s -X POST localhost:8001/v1/control/hold \
     -H 'Content-Type: application/json' -d '{"phase":"query","round":0}'
   curl -s -X POST localhost:8000/v1/round          # 协调端等到超时，整轮失败
   curl -s -X POST localhost:8000/v1/round          # 立即重试：成功提交轮 0
   curl -s -X POST localhost:8000/v1/round          # 再提交轮 1
   curl -s localhost:8001/v1/control/hold           # 查看仍暂扣在卡端的消息
   curl -s -X POST localhost:8001/v1/control/hold/release   # 放行迟到的原查询
   curl -s localhost:8001/v1/state | python -m json.tool     # stale_rejected=1，状态不变
   ```

   放行后迟到的轮 0 查询被卡端 `409 stale_round` 拒绝（残量、待确认候选、
   `latest_round` 全部不变）；`phase="report"` 则只暂扣回报，用于模拟
   “卡端算完后回报超时，改 K 重试”。

等价 curl：

```bash
curl -s -X POST localhost:8000/v1/config -H 'Content-Type: application/json' \
  -d '{"k":4,"max_payload_bytes":1250}'
curl -s -X POST localhost:8000/v1/round | python -m json.tool
curl -s localhost:8000/v1/state | python -m json.tool
curl -s -X POST localhost:8000/v1/control/disconnect -H 'Content-Type: application/json' -d '{"worker":1}'
curl -s -X POST localhost:8000/v1/control/reconnect  -H 'Content-Type: application/json' -d '{"worker":1}'
```

迟到消息专项测试（覆盖 stale_round / stale_epoch / 回报超时改 K 三场景）：

```bash
# 本地三进程
python scripts/test_stale.py
# Compose
docker compose --profile test run --rm stale-test
```

---

## 2. 无 Docker 时的本地三进程实测方式

本仓库的实测是在一台没有 Docker 守护进程的 Debian 12 沙箱里完成的，
因此提供了等价的本机进程启动脚本（使用 Python 3.11 + 虚拟环境）：

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
# 超时演练可调小协调端单次交换超时（默认 10s）：
export SCT_HTTP_TIMEOUT=3
bash scripts/run_local.sh          # 起 coordinator:8000 / worker0:8011 / worker1:8012
python scripts/selftest.py         # 默认即指向上述端口
python scripts/test_stale.py       # 迟到消息/轮次防错乱专项测试
bash scripts/stop_local.sh         # 停止
# 单元测试（协议/选择/残量/轮次守卫）
python tests/test_core.py          # 或 pytest -q tests
```

`scripts/selftest.py` 也支持参数指向任意地址（Compose 自测容器即用
`--base-url http://coordinator:8000 --worker0-url http://worker0:8000 ...`）。

---

## 3. 实现说明

### 3.1 进程与信任边界

- **协调端 `app/coordinator.py`**：唯一持有全局权重 `w`、步号 `step`、
  K/上限配置与逐轮台账。它**不导入、不接触任何样本数据**，所有梯度信息
  只能来自 worker 的 HTTP 消息（符合“协调端只能从进程消息得到梯度”）。
- **卡片端 `app/worker.py`**：每个进程启动时用固定种子生成自己的 256×64
  分片（`app/core.py:make_shard`），持有本端残量 `r_i` 与最近一轮候选缓存。
  梯度端点只接收二进制帧、做纯计算；残量推进只发生在对**已提交轮**的
  ack 应用时（见 3.4）。
- 协调端与 worker 之间的梯度交换用**小端紧凑二进制帧**
  （`application/octet-stream`），控制面与状态查询用 JSON。

### 3.2 数据与“首轮梯度量级明显不同”

- 真实标定系数 `w*` 由种子 `20241204` 生成（64 维，第 0/16/32/48 通道
  加强），两端共用同一个 `w*`，样本数严格相等（各 256）。
- 两端激励尺度不同：卡 0 `scale=2.2`（高增益/强激励工位），卡 1
  `scale=0.55`（低增益/弱激励），噪声按尺度比例配置。这模拟两张卡/两个
  标定工位工况差异，也正是“必须做跨两端全局 Top-K、而不是每端均分 K”的原因。
- 损失 `L_i(w)=1/(2n)||X_i w-y_i||²`，梯度 `g_i(w)=X_i^T(X_i w-y_i)/n`
  （均值口径；两端 n 相等，故协调端 `/2` 平均即等权合并口径的稀疏近似）。
- 实测零权重首轮：`||g_0||=42.91`、`||g_1||=3.09`，**比值 13.89**；
  两端损失分别为 158.05 / 11.41。

### 3.3 协议帧与精确字节账

所有“梯度查询/回报”正文都按实际线上 body 长度记账（不计 HTTP 头）：

| 帧 | 方向 | 布局（小端，无填充） | K=4 尺寸 |
|---|---|---|---|
| `GCQ1` 查询 | coord→worker | magic(4)+round_id u32+ack_round u32+k u16+dims u16+ack_count u16 = 18 B 头；+64×f64 权重 512 B；+ack 维表 2·a B | 首轮 a=0：**530 B/端**；稳态 a 之和=K |
| `GCR1` 回报 | worker→coord | magic(4)+round_id u32+worker u8+count u16+loss f64 = 19 B 头；+每条 `dim u16 + value f64` = 10 B | K=4 每端 4 条：**59 B/端**；满 64 条：659 B/端 |

K=4 一轮 4 个正文的合计：

- 首轮（无 ack）：`2×530 + 2×59 = ` **1178 B**
- 稳态（上一轮共 4 个入选维以 ack 回带，查询合计多 `2×4=8 B`）：**1186 B**
- 对照基线“传输两端完整梯度”（同样的 GCR1 帧、每端 64 条）：
  `2×659 = ` **1318 B**；若把查询权重也算进朴素全量交换则为 **2378 B**。

**配额执行**：每轮开始用与编解码同一个尺寸函数做确定性预检
（`round_byte_estimate` / `query_size` / `report_size`），
`planned > cap` 时直接记 `quota_exceeded` 失败、**一个字节都不发**
（自测用 cap=100 验证 worker 接收计数保持 0）。执行期每条消息后累加
`len(请求正文)+len(响应正文)` 写入轮次记录的 `messages[].body_bytes`；
成功路径还有 `actual > cap` 的防御性检查。因此不存在超额发送。

### 3.4 全局 Top-K、tie-break 与残量递推

每轮流程（协调端 `POST /v1/round`，持有 asyncio 锁串行化）：

1. 协调端取当前 `w`、`step`（本轮 round_id）与上一已提交轮的
   每端入选维表 `ack`，向两端发 GCQ1 查询。
2. worker 先幂等应用上一轮 ack（见下），计算 `g_i(w)` 与候选
   `c_i = g_i + r_i`，返回**本端本地 Top-m**（`m=min(K,64)`）条目与本端损失。
3. 协调端合并两端候选，按 `(-|value|, worker_id, dim)` 排序取前 K，
   得到全局入选项（同值严格按进程号、维号升序）。
4. 稀疏平均更新：`ḡ[j] = (Σ_{入选且 dim=j 的端候选值}) / 2`
   （未入选的端坐标按 0），`w ← w − lr·ḡ`（默认 lr=0.02，可在 config 改）。
5. 两端回报均合法后才原子提交 `step += 1`、`w`、`selected_last`、
   新 ack；任一环节失败只追加 failed 记录，协调端状态不动。

**为什么每端只回本地 Top-K 仍然严格等于全局 Top-K**：任一进入全局前 K 的
`(i,j)`，在端 i 内部按同一顺序的排名不可能超过 K——否则端内就有 ≥K 个
排在它前面的条目，它在全局也不可能进前 K。单元测试用 300 组随机向量
（含大量 ±0.7 同值构造）证明“本地截断合并”与“对 128 个坐标暴力全排序”
结果逐对相同；端到端自测对**每一轮**都调 worker 的 `/v1/debug/candidate`
取完整候选做独立暴力比对，全部一致。

**残量递推**（`WorkerCompressor`）：每端维护 `r_i`，
`c_i^t = g_i^t + r_i^t`；本轮入选的 `(i,j)` 其整份候选值被发送，
`r_i^{t+1}[j] = 0`；未入选则 `r_i^{t+1}[j] = c_i^t[j]`（整份候选留到下轮）。
展开后一个长期未入选的坐标会累积各轮梯度，直到被全局选中时一次性发出，
压缩不丢梯度质量。为保证失败原子性，入选反馈不另开消息，而是**搭在下一轮
查询帧的 `ack_round/ack_dims` 字段**里：失败轮的 worker 处理是纯计算
（只缓存候选，不改残量）；ack 应用是按轮次的绝对值赋值且有
`applied_ack_round` 去重，失败重试同一轮时 ack 重放幂等，不会双重累积。

### 3.5 失败语义与故障演练

- **额度不足**：预检失败，不发消息，`step/w/selected/残量` 均不变
  （自测断言 worker 接收字节为 0）。
- **一端失联**：`POST /v1/control/disconnect {"worker":i}` 把该 worker 的
  梯度端点切到 503（进程仍存活，可随时接通）；协调端按卡 0→卡 1 顺序
  交换并如实记录已发生的正文字节（例如卡 0 成功、卡 1 返回 32 B 紧凑错误体），
  然后整轮失败、不提交。自测覆盖了：
  - 第 0 轮断 worker1：步号 0、零权重、两端残量范数 0、失联端
    `rx_bytes=0/rounds_served=0`；恢复后重试成功且选择与暴力一致；
  - 训练到第 4 轮后断 worker0（此时残量范数已达 91.77/9.11，且上一轮 ack
    在途）：失败前后两端残量范数**逐字节相等**，步号 4→4、权重不变；
    恢复重试后步号 4→5，选择/更新公式/字节账全部核对通过。
- 也可以用进程级方式演练：`docker compose stop worker1`（连接直接失败），
  再 `docker compose start worker1` 后重试。
- **迟到消息（v1.1 新增）**：卡端轮次双守卫把迟到查询挡在状态机之外——
  同代落后轮号 → `409 stale_round`（协调端记录 `stale_round_rejected`），
  跨 epoch（reset 后旧训练，轮号再大也拒）→ `410 stale_epoch`
  （协调端记录 `stale_epoch_rejected`）；两类拒绝都不改残量/候选/最新轮号，
  协调端不提交。本地用 worker 的 `/v1/control/hold` 暂扣端点确定性复现，
  见 3.7 节。

### 3.6 可观测接口

- `GET /v1/state`：`step`、64 维 `weights`、`selected_last`（含 rank/worker/dim/value）、
  最近损失、`total_comm_bytes`、成功/失败轮计数、下一轮将携带的 ack、`epoch`。
- `GET /v1/rounds?limit=`：每轮完整记录（计划/实际字节、4 条正文台账、
  入选项、损失、更新范数、失败原因与错误详情、时间戳、`epoch`）。
- `GET /v1/estimate?k=`：任意 K 的精确字节预算与完整梯度基线。
- `GET /v1/workers`：协调端探测两 worker 的可达性与 offline 标志。
- worker 侧 `GET /v1/state`：完整残量向量与范数、`rx_bytes/tx_bytes`、
  服务轮数、`offline`、`epoch/latest_round`、`gradient_computes`（实际梯度
  计算次数）、`ack_applied_count`（ack 实际结算次数）、`stale_rejected(_bytes)`；
  `POST /v1/debug/candidate` 用给定权重纯计算 `g / r / c`（独立校验用，不改状态）。

### 3.7 轮次防错乱：迟到查询/回报的双守卫（v1.1 修复）

**修复前的缺陷**：worker 的 `/v1/gradient` 对任何送达的查询都无条件执行
`serve_query`，并用查询携带的（可能过时的）权重覆盖 `_pending_round /
_pending_candidate`。卡 0 原查询超时、协调端已提交重试轮与下一轮之后，迟到的
原查询会把卡端**待确认候选顶成旧值**；下一轮 ack 到达时 `_apply_ack` 找不到
匹配的 pending 轮，残量推进被静默跳过，再下一轮的候选与全局权重就此跑偏，
且没有任何报错。

**修复后的状态机**（`app/core.py: WorkerCompressor`，协议帧布局与每轮正文字节
上限完全不变，epoch 走 HTTP 头 `X-SCT-Epoch` 传递、不占帧正文）：

1. **训练代号 epoch（防 reset 旧训练）**：协调端每次 `POST /v1/control/reset`
   先把 `state.epoch += 1`，再随 worker reset 请求下发；worker 切换到新代号、
   残量/计数清零、`latest_round=-1`。非当前 epoch 的查询一律返回
   **HTTP 410 `stale_epoch`**——**即使它的轮号比当前最新轮号更大**。
2. **最新轮号单调守卫（防迟到同代查询）**：worker 记录 `latest_round`，
   只接受 `round_id >= latest_round` 的查询；落后者返回 **HTTP 409
   `stale_round`**。命中任一守卫时**残量、待确认候选、最新轮号全部原样保留**，
   被拒正文不计入训练 `rx/tx_bytes`，单独累计 `stale_rejected(_bytes)`。
3. **同轮重试语义**：`round_id == latest_round` 视为同一步的重试而放行，
   **允许改变 K**——worker 用查询里的新 K 重新计算并回报（`gradient_computes`
   如实 +1）；ack 仍由 `applied_ack_round` 去重，同一份上一轮 ack **只结算一次**，
   残量不会双重推进。
4. **协调端侧**：每个查询帧带 `X-SCT-Epoch` 头；收到 409/410 时整轮失败、
   原因分别记为 `stale_round_rejected / stale_epoch_rejected`，协调端
   `step/w/selected` 不提交。`POST /v1/round` 的回包字段保持不变（仅额外
   附带 `epoch`），每轮正文字节上限与 1178/1186 B 账目不变。
5. **本地延迟注入（暂扣）**：worker 新增
   `POST /v1/control/hold {"phase":"query"|"report","round":?}`、
   `POST /v1/control/hold/release`、`GET /v1/control/hold`。规则一次性生效：
   暂扣 query 时协调端按读超时失败、消息留在卡端，稍后放行即确定性复现
   “迟到原查询”；暂扣 report 时查询照常算完、只压住回报，复现
   “算完后回报超时 → 改 K 重试”。reset 会自动放行所有暂扣消息，避免请求泄漏。

---

## 4. 实测记录（2026-12-04，本沙箱）

环境：Debian 12 (Python 3.11.2)，NumPy 2.4.6 / FastAPI 0.165.1 /
Starlette 1.10.0 / Uvicorn 0.34.2 / httpx 0.29.0 / Pydantic 2.14.4；
12 核 / 15 GB。三进程以 `scripts/run_local.sh` 真实启动（与 Compose 相同的
uvicorn + 同一份 `app/` 代码，超时演练用 `SCT_HTTP_TIMEOUT=3`）。

> 说明：本环境用 get-pip 引导的全新虚拟环境中，pip 解析到 Uvicorn 0.55，
> 它与 FastAPI 0.165 的 native telemetry 存在 `get_logger` 签名不兼容
> （所有请求 500）。已在 `requirements.txt` 把 uvicorn 钉为 `>=0.29,<0.35`，
> 并在两个 FastAPI 应用上显式 `telemetry={tracing/metrics/logs: False}`
> （对旧版 FastAPI 自动回退），不影响任何业务接口。

**单元测试**：`python tests/test_core.py` → `8/8 通过`
（帧往返与尺寸、tie-break、300 组选择等价、残量递推/清零/幂等、K=4 字节账，
外加 stale_round 拒绝且候选保留、stale_epoch 即使轮号更大也拒绝、
同轮换 K 重试与 ack 只结算一次三组新用例）。

**端到端自测**：`python scripts/selftest.py` →
**`206 通过 / 0 失败`**（脚本在任意干净栈上可重复执行，开头自动 reset）。
覆盖：OpenAPI/docs 可达、配置校验 422、配额拒绝且零发送、首轮量级比、
每轮选择与暴力 Top-K 一致、权重更新公式（误差 0）、字节台账三方对账
（协调端记录 vs 两端 `rx/tx_bytes`）、12 轮连续训练收敛、两类失联故障的
原子性与恢复重试。

**迟到消息专项测试**：`python scripts/test_stale.py` →
**`47 通过 / 0 失败`**，三场景关键实测：

| 场景 | 注入方式 | 实测结果 |
|---|---|---|
| A. 旧查询在后续轮提交后送达 | 暂扣 worker0 轮0 query；协调端 3 s ReadTimeout；重试轮0、轮1 提交后放行 | 迟到查询被 `409 stale_round` 拒绝，`stale_rejected=1`、`latest_round` 仍为 1 不回退、残量范数 35.242060 逐分量不变、ack 结算/服务轮数/计算次数不变；随后轮2 与无延迟基线的 3 轮入选项**逐对相同**、权重 `max\|Δw\|=0.00e+00` |
| B. reset 后旧训练查询（轮号更大） | reset 推进 epoch 后，用旧 `X-SCT-Epoch` 手工重放轮9 查询 | 两次均 `410 stale_epoch`（轮 9 > 最新轮 0 仍拒绝）；新训练轮0 正常提交，`latest_round` 不被旧查询带大 |
| C. 回报超时后改 K 重试 | 暂扣 worker0 轮0 report（查询已算完）；K=4→6 重试 | 超时点 `gradient_computes=1, tx=0, rx=530`；重试按 K=6 回报 6 项，**实际梯度计算次数=2**、同轮重试 `latest_round` 仍为 0；下一轮 ack **只结算 1 次**（`ack_applied_count=1`）；2 轮入选项/权重与无延迟 K=6 基线完全一致 |

12 轮 K=4 轨迹、故障字节账等历史实测数据与修复前完全一致（协议帧与字节账
未改动），见下文存档表格。

**K=4 连续 12 轮实测轨迹**（loss 为两端在更新前权重处的平均 MSE）：

| round | 实际字节 | 平均损失 | 全局入选项 `(worker,dim)` |
|---:|---:|---:|---|
| 0 | 1178 | 84.7305 | (0,7)(0,48)(0,54)(0,13) |
| 1 | 1186 | 81.6453 | (0,22)(0,31)(0,17)(0,20) |
| 2 | 1186 | 78.5005 | (0,7)(0,48)(0,10)(0,54) |
| 3 | 1186 | 73.3074 | (0,13)(0,28)(0,14)(0,37) |
| 4 | 1186 | 69.0178 | (0,53)(0,55)(0,41)(0,62) |
| 5 | 1186 | 65.2689 | (0,0)(0,44)(0,33)(0,52) |
| 6 | 1186 | 61.4256 | (0,7)(0,48)(0,22)(0,31) |
| 7 | 1186 | 53.7609 | (0,54)(0,4)(0,1)(0,20) |
| 8 | 1186 | 48.6221 | (0,17)(0,58)(0,56)(0,50) |
| 9 | 1186 | 44.8904 | (0,13)(0,18)(0,59)(0,57) |
| 10 | 1186 | 40.3045 | (0,10)(0,38)(0,37)(0,12) |
| 11 | 1186 | 36.9941 | (0,7)(0,14)(0,48)(0,28) |

后 3 轮均值 40.73 <
前 3 轮均值 81.63×0.8=65.30，断言通过。更长的离线仿真（同协议函数）：
K=4、lr=0.02 跑 40 轮损失 84.73→3.38、64 维全覆盖；200 轮 →0.0241、
128 个 `(端,维)` 槽位中 127 个至少被发送过一次，证明残量机制最终把
所有未入选分量都送了出去。

**故障轮实测字节**：断 worker1（第 0 轮）失败轮台账
`[(0,query,530,200),(0,report,59,200),(1,query,530,503),(1,report,32,503)]`
= **1151 B**（≤ cap 1250；计划预算 1178 B）；中途断 worker0 的失败轮
只发生 2 个正文 = **570 B**。恢复重试轮均为 1178/1186 B 并 committed。

**关于“额度更少”的口径**：本系统把查询正文（含 64 维权重的二进制表示）
也计入限额，因此 K=4 整轮四正文合计约 1.18 KB；而“传输两端完整梯度”
仅回报正文就要 1318 B（若同样计入权重查询则 2378 B）。即使用最严格的
同口径（我们的全部正文 vs 两端完整梯度回报），K=4 实际用量也更低；
配置上限 1250 B 本身也小于 1318 B。若改用 f32 权重或增量权重同步，
查询还可再省 256 B/端（见待补）。

---

## 5. 仓库结构

```
.
├── docker-compose.yml      # coordinator + worker0 + worker1 + 可选 selftest profile
├── Dockerfile              # 三服务共用镜像（python:3.11-slim + requirements）
├── requirements.txt
├── .dockerignore / .gitignore
├── app/
│   ├── core.py             # 数据/梯度/二进制协议/全局Top-K/残量状态机/字节预算/轮次双守卫
│   ├── worker.py           # 卡片端 FastAPI（端口 8000，SCT_WORKER_ID 区分；含暂扣延迟注入）
│   └── coordinator.py      # 协调端 FastAPI（配置/编排/记账/故障注入/epoch 代号/查询）
├── scripts/
│   ├── run_local.sh        # 本机三进程启动（无 Docker 时的实测路径）
│   ├── stop_local.sh
│   ├── selftest.py         # 206 项端到端断言（Compose 与本地通用）
│   └── test_stale.py       # 47 项迟到消息/轮次防错乱专项测试（stale_round/epoch、改K重试）
└── tests/
    └── test_core.py        # 8 组核心单元测试（可直接运行或 pytest）
```

---

## 6. 待补内容 / 已知边界

1. **本沙箱无 Docker 守护进程**（无 `docker`/`podman`/socket，且非 root），
   因此未在此环境实际执行 `docker compose build/up`；已完成 Compose YAML
   解析校验（含新增 `stale-test` profile 服务），且三个服务用与容器内完全
   相同的 uvicorn 命令、同一份 `app/` 在本机进程模式下通过全部自测
   （206 + 47 项断言、8 组单测）。在装有 Docker 的机器上按第 1 节即可启动；
   建议首次在目标环境跑 `docker compose --profile test run --rm selftest`
   与 `docker compose --profile test run --rm stale-test` 复核。
2. **未接真实 GPU / 真实传感器**：按题意用 NumPy CPU 进程模拟两张卡；
   数据为固定种子的合成标定分片（两端尺度差异是刻意构造的演示属性）。
   落地时 worker 可换成 CUDA 上的 NumPy/CuPy 或 PyTorch，`core.py` 的
   协议与选择/残量/轮次守卫逻辑不变，字节账仍按帧正文精确计算。
3. **残量为进程内存态**：`/v1/control/reset` 与容器重建会清零；
   `docker compose stop/start` 重启单个 worker 后该端残量归零（训练继续、
   选择仍正确，只是丢失历史压缩累积）。当前 epoch 也在内存中，容器级重启
   后协调端与 worker 的代号需要重新对齐（协调端 reset 一次即可）；
   如需崩溃续训，可把残量/候选/epoch 快照落盘或由协调端托管。
4. **协议为自有二进制帧**：目标是字节确定、记账严格；epoch 走 HTTP 头
   `X-SCT-Epoch` 传输而不进帧正文，保证 1178/1186 B 字节账不变；
   未做 TLS/鉴权，生产部署应放在可信内网或加 mTLS/反向代理。
5. **超小 cap 的可用性下限**由权重查询体积决定（f64×64=512 B/端）：
   K=4 下 cap 需 ≥1178（首轮）/1186（稳态）才能提交；`GET /v1/estimate`
   与 `POST /v1/config` 的返回会给出精确 required bytes，配额不足时系统
   按设计拒绝本轮而非截断发送。后续可加 f32/差分权重、查询压缩或
   权重版本号+按需同步来进一步压低基线。
6. 学习率目前是全局常量（默认 0.02，可经 `SCT_LR` 或 config 的
   `learning_rate` 调整）；未实现学习率调度与多轮评估指标落库。
7. **轮次守卫的边界**：当前只拒绝 `round_id < latest_round` 的同代迟到查询；
   `round_id > latest_round + 1` 的“跳号”查询在正常协调端编排下不会出现，
   如未来允许多路并发编排，应再加跳号拒绝。暂扣机制默认
   `SCT_HOLD_MAX_WAIT=120s` 自动放行，防止测试异常时请求永久挂住。
8. **迟到回报**目前靠轮次守卫在“下一轮查询”层面拦截（同轮重试的旧回报由
   协调端 `protocol_mismatch` 校验 round/worker 丢弃）；若后续引入异步
   回报通道，可在回报帧侧补同样的 epoch/round 双守卫。
