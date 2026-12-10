> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 真空电子束焊钛壳焊缝熔深微批梯度累积与重排等价引擎

面向钛合金耐压壳体（Ti-6Al-4V）真空电子束焊接场景的微批梯度累积与数值重排对齐服务。项目仅使用 Python 3.11 标准库实现，保障单条、微批、整批、乱序、多真空腔室分片与含定位焊填充帧在熔深特征归一化、定点整数归约、模型梯度步进与 SQLite 状态回滚上的一致性。

## 本地运行与探测

无需安装任何第三方依赖，可直接使用本地 Python 3.11 运行全量单元测试与 CLI 诊断命令：

```bash
# 运行标准库 unittest 全量测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 兼容 pytest 执行
pytest -q

# 运行端到端样例焊道诊断
PYTHONPATH=src python3 -m ebw_titanium_weld.cli demo

# 运行多模式数值等价与故障回放验证
PYTHONPATH=src python3 -m ebw_titanium_weld.cli fault-replay

# 运行七条叙事验收场景（飞溅不变性/混腔分腔等价/重启乱序补齐/并发一次入账/小腔校准/2x 性能）
PYTHONPATH=src python3 -m ebw_titanium_weld.cli acceptance

# 运行吞吐、P95 延迟与线性内存基准探测
PYTHONPATH=src python3 -m ebw_titanium_weld.cli bench --items 400 --batches 10

# 电压各异大批次的 P95 尾延迟与峰值内存 2x 基线对比
PYTHONPATH=src python3 -m ebw_titanium_weld.cli perf --items 2000 --batches 20

# 启动本地 HTTP API 服务
PYTHONPATH=src python3 -m ebw_titanium_weld.cli serve --host 127.0.0.1 --port 8080
```

## 系统架构与子模块职责

工程在 `src/ebw_titanium_weld/` 下按单向无环依赖（DAG）划分为 7 个独立领域子包，跨模块仅通过公开 `contracts.py` 与 `service.py` 交互：

| 子包 | 职责说明 |
| --- | --- |
| `seam_pulse_intake` | 电子束焊脉冲帧解析、因果时间戳截断（拦截未来脉冲）、定位焊/无效电弧掩码隔离、按腔室与工位规范排序与活性摘要计算 |
| `penetration_norm` | 束流/加速电压/聚焦线圈/焊速偏移锚定中心矩统计、跨分片精确矩合并、零方差与空焊道保护、对数域极端电弧置信权重计算、小样本腔室向共用基准收缩的分腔校准与真实腔差发散标记 |
| `chamber_reducer` | 固定 `10^12` 整数缩放二叉树归约器，保障跨腔室与微批累积的严格可结合与可交换性，并支持精确整数减法撤回 |
| `beam_param_step` | 焊缝熔深线性模型微批梯度暂存、L2 范数裁剪、焊道步进衰减学习率调度与工艺版本围栏 |
| `spatter_drift_gate` | 金属蒸气羽流/飞溅异常平滑衰减与隔离门、极端热峰安全归一化权重计算、过期工艺版本拦截 |
| `weld_state_journal` | SQLite WAL 持久化账本（`weld_spec_versions`、`seam_checkpoints`、`spatter_quarantine`、`calibration_groups`、`calibration_group_parts`、`chamber_calibration_records`），提供 `BEGIN IMMEDIATE` 乐观并发锁、幂等提交、乱序微批持久化补齐、滞后焊道撤回与版本回滚指令 |
| `bead_parity_bench` | 六种执行形态（单条/微批/整批/乱序/多腔室/含填充）等价探针、故障注入回放与 `tracemalloc` 线性内存压测 |

## HTTP API 路由

服务基于标准库 `http.server.ThreadingHTTPServer` 暴露 JSON 接口：

- `GET /healthz`：存活检测与当前生效工艺版本查询
- `GET /routes`：查看已注册端点清单
- `GET /api/v1/welds/specs`：查询生效焊道工艺版本、历史版本、提交检查点、飞溅隔离数、累加器快照与最近分腔校准（含小样本收缩与腔差标记）
- `GET /api/v1/welds/chamber-calibrations`：查询各真空腔室的局域/共用基准矩、收缩后有效均值方差、标准化腔差与 `difference_detected`
- `POST /api/v1/welds/commit`：提交一批电子束脉冲帧，支持 `cutoff_ts_ms`、`micro_batch_size` 与 `expected_revision`；携带 `group_key`/`part_key` 时可作为持久化微批分片或校准组终态提交
- `POST /api/v1/welds/calibration-part`：持久化一个可乱序、可重试、重启后可补齐的校准组微批分片（原始帧与摘要入 SQLite）
- `POST /api/v1/welds/calibration-finalize`：合并校准组全部分片并执行一次与整批逐位等价的校准入账；重复 finalize 幂等重放
- `GET /api/v1/welds/calibration-groups`：查询校准组状态与分片
- `POST /api/v1/welds/retract`：按 `batch_key` 撤回滞后异常焊道并执行精确整数回退
- `POST /api/v1/welds/rollback`：回滚至目标 `target_spec_version`，同步重置并围栏隔离下游累加器、优化器与异常门

关键一致性保证：归一化矩与分腔校准只统计闸门通过帧，被隔离飞溅不改变健康焊缝权重；混腔一次提交与按腔/微批写入同一校准组后一次 finalize 的账本完全相同；并发重试与重启补齐均通过 SQLite 事务、主键幂等与进程内锁保证入账一次。

详细数据契约与设计约束见 [docs/SPEC.md](docs/SPEC.md) 与 [docs/DESIGN.md](docs/DESIGN.md)。

## 后续扩展方向

1. **多焊道非线性热输入特征扩展**：在 `penetration_norm` 与 `beam_param_step` 中增加束流-加速电压交叉项与热输入比特征（`V * I / v`），并保持定点整数归约维度自适应。
2. **多通道实时真空度联合门控**：在 `spatter_drift_gate` 中接入真空室残余气压传感器通道，实现低真空失稳与金属飞溅的联合隔离策略。
3. **周期性压缩快照归档**：在 `weld_state_journal` 中增加基于检查点修订号的历史归档与增量重放压缩接口，降低超长服役周期下的 SQLite WAL 体积。

## 容器化部署（可选）

如需以单容器方式运行 HTTP 服务，可执行以下命令（宿主机端口映射到 `18424`）：

```bash
docker compose up -d --build
docker compose down
```
