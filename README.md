# 训练批次加载服务（Training Batch Loader）

图像训练在检查点写完前中断后，续训必须拿回**同一批增强图**。本服务用
FastAPI + Pillow 提供确定性的批次加载：训练端提交随机种子和批大小，服务
按种子打乱图序并随机裁切；批次按批号确认，确认状态写入 SQLite，重启后从
首个未确认批继续，且重取的图序、裁切坐标和图像字节完全一致。

## 目录结构

```
.
├── app/
│   ├── batching.py      # 确定性引擎：种子→图序/裁切框/PNG 字节（纯函数）
│   ├── image_cache.py   # 进程级解码原图缓存：RGB 字节记账 + 单飞合并 + LRU
│   ├── db.py            # SQLite 进度存储（WAL，确认事务）
│   ├── prefetch.py      # 2 线程池 + 每会话两槽预取 + 顺序交付门
│   └── main.py          # FastAPI 路由（/docs 可直接试）
├── samples/             # 固定样例图（10 张，确定性生成，尺寸 256~512）
├── scripts/
│   ├── generate_samples.py  # 重新生成样例图（带种子，可复现）
│   ├── smoke_e2e.py         # 真实 uvicorn 进程的端到端冒烟
│   └── verify_cache_e2e.py  # 缓存复用/超限/同名替换/坏图重取的 HTTP 核验
├── tests/               # pytest：引擎、缓存、管理器、HTTP 层共 26 项
├── requirements.txt      # 运行时依赖（Docker 镜像）
├── requirements-dev.txt  # 测试与核验脚本额外依赖（pytest/httpx）
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 打开交互文档并在页面上直接发请求：
#   http://localhost:8000/docs
```

缓存上限可在启动时配置（单位：留给后续批次复用的 RGB 像素字节数，
即每张保留原图的 `宽×高×3` 之和；默认 64 MiB）：

```bash
IMAGE_CACHE_MAX_BYTES=1048576 docker compose up --build   # 1 MiB 上限
```

不使用 Docker 时：

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt        # 跑测试/核验脚本再装：pip install -r requirements-dev.txt
IMAGE_DIR=./samples DB_PATH=./data/progress.db \
  IMAGE_CACHE_MAX_BYTES=67108864 \
  uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`IMAGE_CACHE_MAX_BYTES=0` 表示不保留解码原图（但同一时刻同名同内容文件的
并发解码仍会合并为一次）。

## API（均在 /docs 可见可试）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/sessions` | 提交 `{"seed": 42, "batch_size": 3}`，返回会话（同参数幂等，返回同一 `session_id`） |
| GET  | `/sessions` | 列出所有会话及进度 |
| GET  | `/sessions/{id}` | 会话详情（`next_batch` 即首个未确认批） |
| GET  | `/sessions/{id}/batches/next` | 取当前批（阻塞到备好；后批先备好也不提前交付） |
| POST | `/sessions/{id}/confirm` | 检查点写完后确认 `{"batch_idx": n}` |
| GET  | `/sessions/{id}/debug` | 查看两个工作槽的 queued/running/ready/error 状态，以及**整个服务**的原图解码次数与缓存字节数（`image_cache` 块，跨所有会话全局统计） |
| GET  | `/health` | 存活探针（Compose/容器 HEALTHCHECK 用） |

批次响应中每张图给出文件名、原图尺寸、裁切左上角、224×224 PNG 的
base64 字节与 sha256，批次另有汇总 `batch_sha256`，方便训练端比对。

### 确认语义（不可跳批）

* 只允许确认 `next_batch` 指向的批号；确认未来批号返回 `409 gap`，游标不动。
* 重复确认已确认批号返回 `409 duplicate`，游标保持不变——**重复确认不会跳批**。
* 全部批确认后再取批返回 `409`。

### 坏图处理

* 批次内任何图像无法解码（或短于 224px），返回 `422`，`bad_images` 列出
  全部问题文件名（basename），**游标不推进、不返回半成品**。
* 修好文件后再次调用 `.../batches/next` 即重试同一批（构建任务自动重新入队）。
* 注意：会话基于建会话时的图像清单（文件名+大小的哈希）。中途增删文件会
  改变清单，修复坏图请**原地替换同名文件**；需要换数据集时请新建会话。

## 解码原图共享缓存（跨种子 / 跨批次复用）

多组训练用不同种子跑同一套样图，而每个批次都要解码同一批原图。服务在
`app/image_cache.py` 中维护**进程级**的解码原图缓存，由两个批次工作线程
和所有会话共享：

1. **命中即裁**：缓存保存解码后的 RGB 原始像素字节（`w×h×3`）。批次构建
   时按 (裁切框) 从缓存字节重建 `PIL.Image` 再裁切、编码；裁切是只读操作，
   每个批次拿到独立的图像对象，线程间不共享可变 `Image`。
2. **单飞合并**：一张图正在解码时，另一个批次若也要读**同名同版本**文件，
   会挂在该次解码的事件上共用结果（`inflight_joins` 计数），不会重复打开
   文件；解码在缓存锁外执行，因此**不同原图仍可并行解码**。
3. **容量按 RGB 像素字节计、LRU 淘汰**：`IMAGE_CACHE_MAX_BYTES`（默认
   64 MiB）是留给后续批次复用的 RGB 字节上限；写入后按最近最少使用淘汰，
   `debug.image_cache.cache_bytes` 始终等于当前保留条目 `w×h×3` 之和。
4. **超大图直通**：单张原图的 RGB 字节超过上限时，照常解码、取批、裁切，
   但**不写入缓存**，调用结束后其像素随批次构建释放（`entries/cache_bytes`
   不增加）。把上限设成 1024 字节即可让全部样图走这条路径。
5. **同名替换即时生效**：每条缓存以文件身份签名
   `(st_dev, st_ino, st_size, st_mtime_ns)` 校验；同名文件被原地改写或
   `rename` 替换后，下一次构建发现签名不符会丢弃旧条目并重新解码，新构建
   的批次读到新内容（正在构建中的旧 future 不受影响——它在替换前已开始）。
6. **坏图语义不变**：解码失败不计入缓存条目；失败的解码计入
   `decode_attempts`，批次仍按原逻辑返回 `422` + 文件名、游标不动；修好
   同名文件后重试会因签名变化而重新解码。

`GET /sessions/{id}/debug` 的响应在原有 `slots` 之外增加服务全局块：

```json
"image_cache": {
  "max_bytes": 67108864,   // 配置的缓存上限（RGB 字节）
  "cache_bytes": 3675696,  // 当前保留的 RGB 像素字节数（10 张样图之和）
  "entries": 10,            // 缓存的原图张数
  "decode_attempts": 10,   // 整个服务实际发起的原图解码次数（含失败/重试）
  "cache_hits": 10,        // 命中保留缓存、未解码的次数
  "inflight_joins": 0,     // 合并到他人进行中解码的次数
  "in_flight": 0           // 当前正在单飞解码的文件数
}
```

这些计数器是进程级的：任意会话的 debug 接口看到的都是同一个缓存的全局
数据。实测两套不同种子的会话各跑完 4 个批次后，10 张样图总共只解码
10 次，第二遍 10 个图位全部 `cache_hits`。

## 确定性是怎么保证的

1. 文件名按字典序排序，消除目录读取顺序的不确定性；
2. 打乱顺序 = `random.Random(seed).shuffle(indices)`，只依赖种子与文件数；
3. 每张图的裁切流独立派生：`Random("crop:{seed}:{batch_idx}:{index}")`，
   其他批次增删不影响本批裁切框；
4. Pillow 固定 `convert("RGB")`、固定 224×224、固定 PNG 保存参数
   （`compress_level=6`），输出字节跨进程/重启一致；
5. 增强字节不入库，SQLite 只存会话与确认状态，重启后按同样参数重建即得
   同样字节。测试已对“重启前后逐字节 sha256 一致”做了实测。

## 并发模型（2 线程 + 预取 + 顺序门）

* 进程级 `ThreadPoolExecutor(max_workers=2)`，全局限流，任何时刻最多两个
  批次在构建；两个工作线程通过同一个 `ImageCache` 共用解码原图（见上一节）。
* 每个会话最多占两个槽：当前批 `next_batch` 与紧接的 `next_batch+1`，
  建会话/确认后立即补槽，两个线程可同时准备当前批和后批。
* **交付门**：取批接口只交付 `next_batch` 对应 future；后批即使先 ready
  也留在槽里等待，当前批确认、游标前进后才会被交付。
* 构建失败的 future 会被摘除并在下次请求时重新提交（同一确定性批次）。

## SQLite 与重启

* `sessions(next_batch, ...)` + `confirmations` 两表，WAL 模式、
  `synchronous=FULL`；确认在 `BEGIN IMMEDIATE` 短事务内同时写确认记录和
  推进游标。
* 启动时 `restore()` 读取所有会话，按各自 `next_batch` 重新预取两槽。
* 数据库与样例挂载于独立路径（`/data/db/progress.db`、`/data/samples`），
  避免卷嵌套遮蔽。

## 实测结果

### 单元/集成测试（pytest，26 项全部通过）

```
.venv/bin/python -m pytest tests/ -q
# 26 passed in ~2s
```

覆盖：种子确定性、跨构建字节一致、不同种子产生不同顺序/裁切、短末批、
坏图文件名上报、gap/duplicate 确认语义、管理器重启续训与字节一致、
两槽预取与顺序门、坏图修复后同批重试、HTTP 422/409/404、全量完成；
新增 `tests/test_image_cache.py` 12 项：缓存命中计数与 RGB 字节记账、
LRU 淘汰、超大图不保留、同文件 4 线程并发只解码 1 次（单飞）、坏文件
并发合并同一失败、不同文件并发解码、同名替换读新内容、坏图计数与修复后
成功、缓存构建与直解字节一致、两异种种子会话共享同一缓存（10 次解码 /
10 条目 / 3,675,696 缓存字节）、管理器坏图重取、HTTP debug 的
`image_cache` 块与顶层 `decode_attempts/cache_bytes` 字段。

### 优化前后逐字节一致性（基线比对）

优化前先用旧引擎对 9 个种子 × 6 种批大小 × 全部批次共 **225 批 / 540 个
图位**录制基线（图序、裁切坐标、逐图 PNG sha256 与完整 PNG 字节）。优化后
用三条路径重建并逐一比对：直解路径（`cache=None`）、默认缓存路径、
`IMAGE_CACHE_MAX_BYTES=1` 的超大图直通路径——**675 次构建全部与基线
逐字节相同**。默认缓存下 10 张样图只发生 10 次解码、530 次命中；1 字节
上限下 540 个图位全部按需解码且缓存始终为 0 字节。

### 缓存专项端到端核验（真实 uvicorn 子进程，`scripts/verify_cache_e2e.py`，179 项检查全 PASS）

脚本在临时目录复制样图、自启两个真实 uvicorn（默认 64 MiB 与 1024 字节
上限各一），走 `/docs` 背后的同一套 HTTP API：

* **复用**：种子 42 与 7 两个会话各跑完 4 批并逐图比对进程内参考构建
  （图序/坐标/PNG 字节全等）；debug 全局块最终为
  `decode_attempts=10, entries=10, cache_bytes=3675696, cache_hits=10`；
* **同名替换**：把 `sample_00.png` 原地换成纯品红 256×256，新建种子 11
  会话；含该图的批次与替换后参考构建字节一致、裁出的中心像素为
  `(255,0,255)`，`decode_attempts` 恰好 10→11；
* **坏图重取**：注入 `broken.jpg` → `422 ["broken.jpg"]`、游标停在第 3
  批、重试仍 422；同名替换为有效 PNG 后同批 200，解码计数增长，随后按序
  跑完并以 409 收尾；
* **超限**：1024 字节上限的服务上全部 4 批（含短末批）200 且字节与参考
  一致，每次 debug 均为 `cache_bytes=0, entries=0`，全程 10 次按需解码；
* 另对 `http://127.0.0.1:8000` 的在跑服务做过 `--base-url` 模式核验
  （12 项全 PASS），并用 curl 直接查看 `/sessions/{id}/debug` 的
  `image_cache` 块。

复现：

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -I scripts/smoke_e2e.py
.venv/bin/python scripts/verify_cache_e2e.py
# 或对 docker compose 起的容器：
#   IMAGE_CACHE_MAX_BYTES=67108864 docker compose up --build
#   .venv/bin/python scripts/verify_cache_e2e.py --base-url http://127.0.0.1:8000
```

### 端到端冒烟（真实 uvicorn 子进程，`scripts/smoke_e2e.py`，全 PASS）

* `BUILD_DELAY=0.3s` 人为放慢构建：debug 显示每会话恰有槽 `[0,1]`；
  首次取批 0.03s 返回（预取已就绪），且交付的必为批 0（后批先备好被门控）；
* 未确认批 0 时重复取批返回相同 `batch_sha256`；
* 确认批 0 后重复确认 → `duplicate`、游标停在 1；跳批确认 → `gap`；
* **未确认批 1 时杀掉进程再启动**：新进程会话 `next_batch=1`，重取批 1 的
  文件名、裁切坐标、逐图 sha256、解码后字节与重启前完全一致；
* 注入截断 JPEG：返回 `422 {"bad_images": ["broken.jpg"]}`，游标不动，
  重试仍 422；替换为有效 PNG 后同批成功，随后按序跑完并以 409 收尾。

### 并发压力（两会话同时预取）

包装构建函数计数实际并发，断言峰值不超过 2；两会话各自槽位均为
`{0,1}`，且跨会话交付仍严格按批 0→批 1 顺序。结果：
`CONCURRENCY OK (max simultaneous workers never exceeded 2)`。

复现：

```bash
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -I scripts/smoke_e2e.py
.venv/bin/python scripts/verify_cache_e2e.py
```

## 待补项 / 已知边界

1. **交付环境无 Docker**：该沙箱没有 `docker`/`compose` 二进制与守护进程，
   无 root 且禁止 unprivileged user namespace，因此 `docker compose up
   --build` 未能在本机实跑。已完成的核对：`docker-compose.yml` 通过 YAML
   解析与 `${IMAGE_CACHE_MAX_BYTES:-...}` 插值验证；Dockerfile 结构未变、
   仅新增缓存默认环境变量；依赖按 `requirements.txt` 锁定版本（Python
   3.11）在虚拟环境安装；容器启动命令 `uvicorn app.main:app
   --host 0.0.0.0 --port 8000` 及全部相关环境变量已在本机以 127.0.0.1:8000
   实跑，`/docs`、`/health`、debug 的 `image_cache` 块与全部核验脚本通过。
   仍需在有 Docker 的机器上执行一次 `docker compose up --build` 与
   `python scripts/verify_cache_e2e.py --base-url http://localhost:8000`
   做容器内验收。
2. 缓存只在进程内存中，重启后清空（确定性引擎保证重建字节一致，缓存只是
   加速层）；缓存统计为**进程级**全局值，不按会话拆分。
3. 批次图像以 base64 内嵌 JSON，单机样例集足够；超大批/高分辨率场景应
   改为二进制下载端点（如 `/batches/{idx}/items/{n}`）并加压缩。
4. 取批接口在线程池 future 上同步阻塞（FastAPI 线程池承载），当前两线程
   模型下没问题；多会话高并发时应换成 `asyncio` + `run_in_executor` 并
   增加请求级超时/取消。
5. 目前无认证与多租户隔离；训练端与服务默认部署在可信内网。
6. 样例清单变更（增删/替换文件导致大小变化）会改变 `manifest` 与派生的
   `session_id`；已持久化会话仍按旧清单参数重建，若文件被删会在构建期
   报坏图。原地同名替换（内容修复/更新）不影响会话与游标，缓存按文件签名
   自动失效；数据集轮换（增删文件）建议显式新建会话，后续可加清单版本
   校验接口。
7. 裁切固定 224×224；若需要可配置裁切尺寸，应纳入会话参数并参与
   `session_id` 派生，避免同种子下参数漂移。
