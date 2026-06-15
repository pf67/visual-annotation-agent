# 视觉标注 Agent 使用说明

`visual_annotation_agent.py` 是把本轮 Codex 人工标注流程封装出来的可移植 agent。它不依赖某个固定模型，只要求视觉大模型提供 OpenAI-compatible `chat/completions` 接口，并支持 `image_url` 输入。

## 工作流

1. 本地 CV 高召回候选
   - 使用局部暗目标、边缘、高通纹理等信号生成小目标候选框。
   - 候选宁可多，不直接写 XML。

2. VLM 候选判定
   - 对每个候选生成带绿色框的局部 crop。
   - 发送给视觉大模型，要求只返回 JSON：

```json
{"target_present": true, "confidence": 0.85, "reason": "visible tank on land"}
```

3. 本地规则仲裁
   - 只接受 `target_present=true` 且置信度达到阈值的候选。
   - 对同一目标的多个候选做聚类合并。
   - 用 `max_objects` 限制最终目标数量。

4. 可审计产物
   - `candidate_checks.csv`：每个候选的 VLM 判定。
   - `final_decisions.csv`：最终保留框。
   - `vlm_responses.jsonl`：原始模型响应。
   - `validation.jsonl`：XML 与 gold 验收结果。
   - `*_candidate_sheet.jpg`：候选复核图。
   - `*_after_apply.jpg`：从最终 XML 读回后生成的复核图。
   - `acceptance_report.md`：验收报告。

## qwen35b 验收命令

```powershell
$picture = ([string][char]0x753b) + ([string][char]0x9762)
$imgDir = Join-Path (Join-Path $HOME 'Documents') (Join-Path $picture 'war_recon_klein_round_02_100_each\B_coastal_ground_tanks_variants')
$img = Join-Path $imgDir 'B001_dawn_fog_sensor01.png'
$gold = Join-Path $imgDir 'B001_dawn_fog_sensor01.xml'

python .\visual_annotation_agent.py run `
  --image $img `
  --out-dir .\agent_acceptance_qwen35b_B001 `
  --xml-dir .\agent_acceptance_qwen35b_B001\xml `
  --gold-xml $gold `
  --expected-objects 2 `
  --scene-hint "High-altitude coastal UAV reconnaissance. Sea must be empty; targets are tiny land tanks near smoke." `
  --max-candidates 16 `
  --max-objects 2 `
  --min-confidence 0.55 `
  --gold-iou-threshold 0.30
```

默认模型端点：

```text
http://127.0.0.1:28081/v1/chat/completions
Qwen3.6-35B-A3B-APEX-I-Compact.gguf
```

先检查端点：

```powershell
python .\visual_annotation_agent.py probe
```

## 迁移到其他视觉大模型

如果另一个模型兼容 OpenAI `chat/completions`，只需要替换：

```powershell
--endpoint http://127.0.0.1:8000/v1/chat/completions
--model your-vlm-model-name
```

如果目标定义不同，替换：

```powershell
--label tank
--target-description "tank or armored tracked vehicle on land"
--negative-description "roads, beach marks, waves, tree lines, shadows, smoke, terrain texture, sensor artifacts, or unidentifiable blobs"
--scene-hint "..."
```

## B001 qwen35b 验收结果

本地 qwen35b 验收输出：

```text
overall: PASS
candidates_checked: 16
final_objects: 2
bad_count: 0
gold_match: matched 2/2 at IoU>=0.3
best_iou: 0.623
best_iou: 0.775
```

对应输出目录：

```text
C:\Users\pf67\Documents\自动标注\agent_acceptance_qwen35b_B001
```

