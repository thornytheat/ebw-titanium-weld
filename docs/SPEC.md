# 数据契约与接口规范

## 1. 电子束焊脉冲帧（`SeamPulseFrame`）

| 字段 | 类型 | 约束与说明 |
| --- | --- | --- |
| `frame_id` | `str` | 非空脉冲唯一标识 |
| `chamber_id` | `str` | 真空腔室编号（如 `CH-VAC-01`） |
| `pass_no` | `int` | 焊道序号，`>= 1` |
| `station_mm` | `float` | 焊缝工位坐标（mm），默认 `>= 0.0` |
| `pulse_ts_ms` | `int` | 脉冲采集时间戳（ms），需满足 `min_ts_ms <= pulse_ts_ms <= cutoff_ts_ms` |
| `beam_current_ma` | `float` | 电子束流（mA），有限数值，`0..500` |
| `accel_voltage_kv` | `float` | 加速电压（kV），有限数值，`>= 0` |
| `focus_coil_ma` | `float` | 聚焦线圈电流（mA），有限数值 |
| `travel_speed_mms` | `float` | 焊接速度（mm/s），活性帧须 `>= 0.01` |
| `measured_depth_mm` | `float` | 实测焊缝熔深（mm），活性帧须 `>= 0.0` |
| `target_depth_mm` | `float` | 目标工艺熔深（mm），活性帧须 `> 0.0` |
| `spec_version` | `int` | 焊道工艺版本号，`>= 1` |
| `is_tack_weld` | `bool` | 定位焊/起收弧填充标记，`true` 时贡献严格为 0 |
| `is_valid_arc` | `bool` | 有效电弧掩码，`false` 时贡献严格为 0 |
| `vapor_plume_index` | `float` | 金属蒸气羽流/飞溅指数，`>= 0.0` |

## 2. 定点归约与模型参数契约

- 归约标度：`FIXED_SCALE = 10^12`，量化采用 `ROUND_HALF_EVEN`。
- 模型权重维度：`DEFAULT_PARAM_DIM = 5`，依次对应 `[bias, beam_current_z, accel_voltage_z, focus_coil_z, travel_speed_z]`。
- 学习率衰减：`lr(t) = max(min_lr, base_lr / (1 + decay_rate * t))`。
- L2 范数裁剪：当梯度范数超过 `clip_norm` 时按 `clip_norm / raw_norm` 等比缩放。

## 3. SQLite 持久化表结构

1. `weld_spec_versions`：`spec_version`（主键）、`revision`、`status`（`ACTIVE`/`SUPERSEDED`/`ROLLED_BACK`）、`step_index`、`weights_json`、`note`、`created_at`。
2. `seam_checkpoints`：`batch_key`（主键）、`spec_version`、`revision`、`step_index`、`status`（`COMMITTED`/`RETRACTED`/`ROLLED_BACK`）、`payload_digest`、`active_frames`、`mean_loss`、`weights_before_json`、`weights_after_json`、`shard_totals_json`、`retract_reason`、`created_at`。
3. `spatter_quarantine`：`id`（自增主键）、`batch_key`、`frame_id`、`chamber_id`、`spec_version`、`vapor_plume_index`、`depth_delta_mm`、`reason`、`created_at`。

## 4. HTTP JSON 端点契约

### `GET /healthz`
返回 `200 OK`：
```json
{"active_spec_version": 1, "service": "ebw_titanium_weld", "status": "ok"}
```

### `GET /routes`
返回 `200 OK` 及所有已注册路由列表。

### `GET /api/v1/welds/specs`
返回 `200 OK`，包含 `active_spec`、`specs`、`checkpoints_count`、`checkpoints`、`quarantine_count`、`optimizer_state`、`accumulator`、`chamber_calibrations`（最近一次入账批次的分腔收缩校准）与 `calibration_groups`（持久化校准组状态）。

### `GET /api/v1/welds/chamber-calibrations`
返回 `200 OK`，包含 `batch_key`（缺省为最近写入校准记录的批次）与 `chamber_calibrations`：每个腔室的样本数、局域均值/标准差、共用基准均值/标准差、收缩后 `effective_mean/effective_std`、收缩权重、标准化腔差 `divergence_z`、`difference_detected` 与 `baseline_source`（`chamber_local`/`shrunk_shared_baseline`/`shared_baseline`）。

### `POST /api/v1/welds/commit`
请求体：
```json
{
  "batch_key": "PASS-A-001",
  "cutoff_ts_ms": 1765000010000,
  "micro_batch_size": 4,
  "expected_revision": 0,
  "frames": []
}
```
响应状态码：首次提交返回 `201 Created`，幂等重放返回 `200 OK`，参数校验失败返回 `400 Bad Request`，乐观锁/版本围栏/摘要冲突返回 `409 Conflict`。

同一端点也支持校准组透传：携带 `group_key` 与 `part_key`（或 `micro_batch_key`/`shard_key`）时按持久化微批分片入库（不触发梯度步进）；携带 `group_key` 与 `finalize_group: true`（或 `finalize`/`complete`）时对该组执行一次等价整批校准。

### `POST /api/v1/welds/calibration-part`
请求体：`{"group_key": "PASS-A-GROUP", "part_key": "mb-00", "cutoff_ts_ms": 1765000010000, "frames": []}`。
将一个微批分片持久化到 `calibration_group_parts`（含原始帧 JSON 与载荷摘要），支持任意顺序到达与同键幂等重试；相同 `(group_key, part_key)` 不同摘要返回 `409 Conflict`。首次写入返回 `201`，重放返回 `200`。

### `POST /api/v1/welds/calibration-finalize`
请求体：`{"group_key": "PASS-A-GROUP", "batch_key": "PASS-A-001", "micro_batch_size": 4, "cutoff_ts_ms": 1765000010000, "expected_revision": 0}`。
合并组内全部微批（顺序无关、重启后可补齐），执行且仅执行一次与整批 `commit_batch` 逐位等价的校准步进并写入 `seam_checkpoints`；组已完成时重放历史检查点返回 `200` 且不再入账。未知 `group_key` 返回 `404`。

### `GET /api/v1/welds/calibration-groups`
不带查询参数返回全部校准组；`?group_key=PASS-A-GROUP` 返回单个组及其分片（不含帧体）。

### `POST /api/v1/welds/retract`
请求体：`{"batch_key": "PASS-A-001", "reason": "late_sensor_fault"}`。成功返回 `200 OK`，未知批次返回 `404 Not Found`。

### `POST /api/v1/welds/rollback`
请求体：`{"target_spec_version": 1, "reason": "spatter_drift_recovery"}`。成功返回 `200 OK` 与 `RollbackDirective`，目标版本不存在返回 `404 Not Found`。

## 5. CLI 子命令契约

- `python3 -m ebw_titanium_weld.cli demo`：输出样例提交诊断 JSON（含分腔校准）。
- `python3 -m ebw_titanium_weld.cli bench --items 400 --batches 10`：输出吞吐、P50/P95 耗时、峰值内存（KB）、全/半规模线性比、尾延迟比与 2× 判定 JSON。
- `python3 -m ebw_titanium_weld.cli perf --items 2000 --batches 20`：电压各异大批次相对基准的 P95 尾延迟与峰值内存 2× 基线对比。
- `python3 -m ebw_titanium_weld.cli acceptance`：回放七条叙事验收场景（飞溅不变性、混腔/分腔等价、重启乱序补齐、并发一次入账、小腔校准与腔差、2× 性能），全部通过时退出码 0。
- `python3 -m ebw_titanium_weld.cli fault-replay`：输出 6 模式等价性与 4 类故障隔离验证结果 JSON。
- `python3 -m ebw_titanium_weld.cli serve --host 0.0.0.0 --port 8080`：启动 HTTP 服务。

## 6. 叙事验收不变量

1. **飞溅隔离不偏移健康权重**：归一化矩与分腔收缩校准只使用闸门正权重（未隔离）帧；同一健康集合无论是否混入被隔离飞溅帧，校准整数向量与更新后权重逐位一致。
2. **混腔与分腔同账**：同一帧集合的单次混腔提交，与按腔室/微批写入同一 `calibration_group` 后一次 finalize 的账本（`shard_totals`、`weights_after`、revision）完全相同。
3. **重启乱序补齐等价整批**：分片持久化于 SQLite，进程重启后以任意顺序补齐剩余分片并 finalize，结果与一次性整批提交相同。
4. **并发重试一次生效**：同一 `batch_key`/校准组的并发提交或重试由进程内 RLock、SQLite `BEGIN IMMEDIATE` 与主键/幂等摘要共同保证仅一条检查点、一次 revision 推进。
5. **小腔及时校准且腔差可见**：每个有合格帧的腔室立即得到有限校准；样本不足时向共用基准收缩，并保留局域均值与标准化腔差/`difference_detected`，真实腔差不会被共用基准掩盖。
6. **大批次 2× 性能限**：电压各异的大批次处理中，P95 尾延迟与峰值内存相对同构基准均不超过 2 倍，且内存随帧数线性增长。
