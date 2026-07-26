"""任务结果报告的结构化模型与 HTML 渲染器。

报告只依赖 presentation 层已经序列化的字典，因此既可以被 HTTP 路由复用，
也可以被离线脚本、测试或未来的前端应用直接复用。模板不读取任务仓储，避免
展示层反向依赖 application/data 层。
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Any


_STAGE_LABELS = {
    "source_file": "输入文件",
    "normalize": "文件标准化",
    "page_layout_plan": "页面布局规划",
    "block_split_execute": "文本块切分",
    "block_provider_matrix": "多模型识别",
    "block_referee_decision": "结果裁判",
    "agent_verification_result": "字段核对",
    "verification_overlay": "视觉证据",
    "verification_overlay_image": "核对覆盖图",
    "unknown_glyphs": "未知字形清单",
    "unknown_glyphs_contact_sheet": "未知字形裁图",
    "verification_result": "最终核对结果",
}

_STATUS_LABELS = {
    "PASS": "通过",
    "FAIL": "失败",
    "REVIEW": "待复核",
    "RUNNING": "执行中",
    "PENDING": "排队中",
    "SUCCEEDED": "已完成",
    "FAILED": "失败",
}


def build_structured_report(
    task_payload: Mapping[str, Any],
    *,
    artifacts: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """把任务 payload 归一化为稳定的报告合同。"""

    verification = _mapping(task_payload.get("verification"))
    summary = _mapping(verification.get("summary"))
    report = _mapping(task_payload.get("report"))
    if not summary:
        summary = _mapping(report.get("summary"))
    status = str(verification.get("status") or report.get("status") or task_payload.get("status") or "UNKNOWN")
    artifact_items = [dict(item) for item in (artifacts or task_payload.get("artifacts") or []) if isinstance(item, Mapping)]
    steps = _build_steps(task_payload, verification, artifact_items)
    canvas = _build_canvas_config(artifact_items)
    checked = _number(summary.get("checkedFieldCount"))
    passed = _number(summary.get("passCount"))
    failed = _number(summary.get("failCount"))
    review = _number(summary.get("reviewCount"))
    finished_at = task_payload.get("finishedAt")
    created_at = task_payload.get("createdAt")
    return {
        "reportVersion": "1.0",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "task": {
            "taskId": task_payload.get("taskId"),
            "traceId": task_payload.get("traceId"),
            "taskKind": task_payload.get("taskKind"),
            "documentId": task_payload.get("documentId"),
            "pipelineProfile": task_payload.get("pipelineProfile"),
            "status": status,
            "statusLabel": _status_label(status),
            "createdAt": created_at,
            "startedAt": task_payload.get("startedAt"),
            "finishedAt": finished_at,
        },
        "overview": {
            "checkedFieldCount": checked,
            "passCount": passed,
            "failCount": failed,
            "reviewCount": review,
            "passRate": round(passed / checked * 100, 1) if checked else 0,
            "durationMs": _duration_ms(task_payload.get("startedAt"), finished_at),
        },
        "steps": steps,
        "keyResults": _build_key_results(task_payload, verification, report, status),
        "artifacts": artifact_items,
        "canvas": canvas,
        "raw": dict(task_payload),
    }


def render_task_report_html(
    task_payload: Mapping[str, Any],
    *,
    artifacts: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """渲染可打印、无外部依赖的单文件 HTML 报告。"""

    report = build_structured_report(task_payload, artifacts=artifacts)
    encoded_report = json.dumps(report, ensure_ascii=False).replace("</", "<\\/")
    task = report["task"]
    overview = report["overview"]
    status = str(task["status"])
    steps_html = "".join(_render_step(step, index + 1) for index, step in enumerate(report["steps"]))
    key_results_html = "".join(_render_key_result(item) for item in report["keyResults"])
    artifacts_html = "".join(_render_artifact(item) for item in report["artifacts"])
    fields_html = _render_fields(report["raw"])
    chart = _render_chart(overview)
    canvas = report["canvas"]
    canvas_notice = "" if canvas["available"] else "<div class=\"empty\">当前任务没有可用的原图或 page_layout_plan，无法绘制第一步分发框。</div>"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <link rel="icon" href="data:,">
  <title>背标核对报告 · {html.escape(str(task.get('taskId') or '未命名任务'))}</title>
  <style>
    :root {{ color-scheme: light; --ink:#172033; --muted:#718096; --line:#e7ebf2; --surface:#fff; --canvas:#f5f7fb; --brand:#3858e9; --pass:#159570; --fail:#d44955; --review:#c57b08; }}
    * {{ box-sizing:border-box; }} html,body {{ max-width:100%; overflow-x:hidden; }} body {{ margin:0; color:var(--ink); background:var(--canvas); font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; }}
    .shell {{ width:100%; max-width:1180px; margin:0 auto; padding:32px 22px 64px; }}
    .hero {{ display:flex; align-items:flex-start; justify-content:space-between; gap:20px; margin-bottom:24px; }}
    h1,h2,h3,p {{ margin:0; }} h1 {{ font-size:30px; letter-spacing:-.03em; }} h2 {{ font-size:18px; margin-bottom:14px; }} h3 {{ font-size:15px; }}
    .eyebrow {{ color:var(--brand); font-size:12px; font-weight:700; letter-spacing:.12em; text-transform:uppercase; }}
    .meta {{ color:var(--muted); margin-top:5px; word-break:break-all; }}
    .actions {{ display:flex; gap:8px; }} button {{ border:1px solid var(--line); border-radius:9px; background:#fff; color:var(--ink); padding:8px 12px; cursor:pointer; }} button:hover {{ border-color:var(--brand); color:var(--brand); }}
    .status {{ display:inline-flex; align-items:center; border-radius:999px; padding:6px 12px; font-weight:700; background:{_status_bg(status)}; color:{_status_fg(status)}; white-space:nowrap; }}
    .grid {{ display:grid; gap:16px; }} .kpis {{ grid-template-columns:repeat(5,minmax(0,1fr)); margin-bottom:16px; }} .two {{ grid-template-columns:minmax(0,1.35fr) minmax(300px,.65fr); margin-bottom:16px; }}
    .card {{ background:var(--surface); border:1px solid var(--line); border-radius:16px; padding:20px; box-shadow:0 5px 20px rgba(28,39,74,.04); }} .kpi-label {{ color:var(--muted); font-size:12px; }} .kpi-value {{ font-size:26px; font-weight:750; margin-top:3px; }}
    .kpi.pass .kpi-value {{ color:var(--pass); }} .kpi.fail .kpi-value {{ color:var(--fail); }} .kpi.review .kpi-value {{ color:var(--review); }}
    .bar {{ height:10px; overflow:hidden; display:flex; border-radius:999px; background:#edf0f5; margin:14px 0 8px; }} .bar span {{ height:100%; }} .bar .pass {{ background:var(--pass); }} .bar .fail {{ background:var(--fail); }} .bar .review {{ background:var(--review); }}
    .legend {{ display:flex; flex-wrap:wrap; gap:12px; color:var(--muted); font-size:12px; }} .legend i {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:5px; }}
    .timeline {{ display:grid; gap:0; }} .step {{ display:grid; grid-template-columns:32px minmax(0,1fr); gap:12px; position:relative; padding-bottom:18px; }} .step>div:last-child {{ min-width:0; }} .step p {{ overflow-wrap:anywhere; }} .step:last-child {{ padding-bottom:0; }} .step:not(:last-child)::before {{ content:""; position:absolute; left:15px; top:31px; bottom:0; width:2px; background:#e8ebf2; }} .step-dot {{ width:30px; height:30px; border-radius:50%; display:grid; place-items:center; color:#fff; background:var(--brand); font-size:12px; font-weight:700; z-index:1; }} .step-dot.pass {{ background:var(--pass); }} .step-dot.fail {{ background:var(--fail); }} .step-dot.review {{ background:var(--review); }} .step-head {{ display:flex; justify-content:space-between; gap:12px; }} .step-summary {{ color:var(--muted); margin-top:3px; }}
    .result-list {{ display:grid; gap:10px; }} .result {{ border-left:3px solid var(--brand); padding:9px 12px; background:#f8f9fd; border-radius:0 9px 9px 0; }} .result strong {{ display:block; }}
    table {{ width:100%; border-collapse:collapse; }} th,td {{ border-bottom:1px solid var(--line); padding:11px 9px; text-align:left; vertical-align:top; }} th {{ color:var(--muted); font-size:12px; font-weight:600; }} td {{ word-break:break-word; }} .diff {{ color:var(--fail); }}
    .chip {{ display:inline-flex; border-radius:999px; padding:2px 8px; font-size:12px; font-weight:700; background:#eef1f8; color:var(--muted); }} .chip.pass {{ color:var(--pass); background:#e6f6f0; }} .chip.fail {{ color:var(--fail); background:#fcebed; }} .chip.review {{ color:var(--review); background:#fff4df; }}
    details {{ border-top:1px solid var(--line); padding:12px 0; }} details:first-child {{ border-top:0; }} summary {{ cursor:pointer; font-weight:650; }} pre {{ max-height:260px; overflow:auto; background:#f7f8fb; border-radius:8px; padding:12px; font-size:12px; }}
    .muted {{ color:var(--muted); }} .empty {{ color:var(--muted); padding:10px 0; }} .section {{ margin-top:16px; }}
    .canvas-heading {{ display:flex; align-items:flex-start; justify-content:space-between; gap:16px; margin-bottom:14px; }} .canvas-layout {{ min-width:0; display:grid; grid-template-columns:minmax(0,1fr) 290px; gap:16px; align-items:start; }} .canvas-wrap {{ min-width:0; min-height:220px; display:grid; place-items:center; padding:12px; overflow:auto; background:#eef1f7; border:1px solid var(--line); border-radius:12px; }} #dispatchCanvas {{ display:block; max-width:100%; height:auto; border-radius:6px; box-shadow:0 4px 14px rgba(20,30,60,.12); cursor:crosshair; }} .dispatch-list {{ min-width:0; display:grid; gap:8px; max-height:540px; overflow:auto; }} .dispatch-item {{ border:1px solid var(--line); border-left:3px solid var(--brand); border-radius:9px; padding:10px; background:#fff; cursor:pointer; }} .dispatch-item:hover,.dispatch-item.active {{ border-color:var(--brand); background:#f3f5ff; }} .dispatch-item.ignored {{ border-left-color:#aab2c4; opacity:.75; }} .dispatch-item-head {{ display:flex; justify-content:space-between; gap:8px; font-weight:700; }} .dispatch-item-result {{ margin-top:7px; padding-top:7px; border-top:1px solid var(--line); overflow-wrap:anywhere; }} .dispatch-item-meta {{ color:var(--muted); font-size:12px; margin-top:2px; overflow-wrap:anywhere; }}
    @media (max-width:820px) {{ .shell {{ padding:22px 14px 44px; }} .hero {{ display:block; }} .actions {{ margin-top:14px; }} .kpis {{ grid-template-columns:repeat(2,minmax(0,1fr)); }} .two {{ grid-template-columns:1fr; }} .canvas-heading {{ display:block; }} #canvasStatus {{ margin-top:8px; }} .canvas-layout {{ grid-template-columns:1fr; }} .dispatch-list {{ max-height:300px; }} .table-wrap {{ overflow:auto; }} table {{ min-width:680px; }} }}
    @media print {{ body {{ background:#fff; }} .shell {{ max-width:none; padding:0; }} .actions {{ display:none; }} .card {{ box-shadow:none; break-inside:avoid; }} .section {{ break-inside:avoid; }} }}
  </style>
</head>
<body>
  <main class="shell">
    <header class="hero">
      <div><div class="eyebrow">Backlabel Verify · Structured Report</div><h1>背标核对结果</h1><p class="meta">任务 {html.escape(str(task.get('taskId') or '-'))} · Trace {html.escape(str(task.get('traceId') or '-'))}</p></div>
      <div class="actions"><span class="status">{html.escape(str(task.get('statusLabel') or status))}</span><button type="button" onclick="window.print()">打印 / 导出 PDF</button><button type="button" onclick="downloadJson()">下载 JSON</button></div>
    </header>
    <section class="grid kpis">
      <div class="card"><div class="kpi-label">核对字段</div><div class="kpi-value">{overview['checkedFieldCount']}</div></div>
      <div class="card kpi pass"><div class="kpi-label">通过</div><div class="kpi-value">{overview['passCount']}</div></div>
      <div class="card kpi fail"><div class="kpi-label">失败</div><div class="kpi-value">{overview['failCount']}</div></div>
      <div class="card kpi review"><div class="kpi-label">待复核</div><div class="kpi-value">{overview['reviewCount']}</div></div>
      <div class="card"><div class="kpi-label">通过率</div><div class="kpi-value">{overview['passRate']}%</div><div class="muted">{_duration_text(overview['durationMs'])}</div></div>
    </section>
    <section class="grid two">
      <div class="card"><h2>关键结果分布</h2>{chart}<div class="legend"><span><i style="background:var(--pass)"></i>通过 {overview['passCount']}</span><span><i style="background:var(--fail)"></i>失败 {overview['failCount']}</span><span><i style="background:var(--review)"></i>待复核 {overview['reviewCount']}</span></div></div>
      <div class="card"><h2>任务信息</h2><p><span class="muted">文件 / 文档</span><br>{html.escape(str(task.get('documentId') or '未提供 documentId'))}</p><p class="section"><span class="muted">Pipeline</span><br>{html.escape(str(task.get('pipelineProfile') or '-'))}</p><p class="section"><span class="muted">完成时间</span><br>{html.escape(str(task.get('finishedAt') or '尚未完成'))}</p></div>
    </section>
    <section class="card section"><div class="canvas-heading"><div><h2>第一步任务分发画布</h2><p class="muted">原始任务截图 + page_layout_plan 分发区域。点击区域或右侧条目可互相定位。</p></div><span id="canvasStatus" class="chip review">加载中</span></div>{canvas_notice}<div class="canvas-layout" id="dispatchCanvasLayout"><div class="canvas-wrap"><canvas id="dispatchCanvas" aria-label="第一步任务分发标注画布"></canvas></div><div class="dispatch-list" id="dispatchList" aria-label="任务分发区域列表"></div></div></section>
    <section class="card section"><h2>步骤与关键结果</h2><div class="timeline">{steps_html or '<div class="empty">暂无阶段数据</div>'}</div></section>
    <section class="card section"><h2>字段核对明细</h2>{fields_html}</section>
    <section class="card section"><h2>关键结论</h2><div class="result-list">{key_results_html or '<div class="empty">任务尚未产生核对结论</div>'}</div></section>
    <section class="card section"><h2>Artifact 产物索引</h2>{artifacts_html or '<div class="empty">暂无产物</div>'}</section>
  </main>
  <script>
    const REPORT_DATA = {encoded_report};
    function downloadJson() {{ const blob = new Blob([JSON.stringify(REPORT_DATA,null,2)],{{type:'application/json'}}); const a=document.createElement('a'); a.href=URL.createObjectURL(blob); a.download='backlabel-report-'+(REPORT_DATA.task.taskId||'task')+'.json'; a.click(); URL.revokeObjectURL(a.href); }}
    function setCanvasStatus(text, cls) {{ const el=document.getElementById('canvasStatus'); if (!el) return; el.textContent=text; el.className='chip '+(cls||'review'); }}
    function canvasBox(box, width, height) {{ const values=[box.left,box.top,box.width,box.height].map(Number); const pixel=values.some(value=>Math.abs(value)>1); return {{left:pixel?values[0]:values[0]*width, top:pixel?values[1]:values[1]*height, width:pixel?values[2]:values[2]*width, height:pixel?values[3]:values[3]*height}}; }}
    function initDispatchCanvas(image, layout) {{
      const canvas=document.getElementById('dispatchCanvas'); const list=document.getElementById('dispatchList'); if (!canvas||!list) return;
      const ctx=canvas.getContext('2d'); const chunks=Array.isArray(layout.chunks)?layout.chunks:[]; const verificationItems=REPORT_DATA.raw?.verification?.items||[]; const resultByKey=new Map(verificationItems.map(item=>[item.fieldKey,item])); canvas.width=image.naturalWidth; canvas.height=image.naturalHeight;
      let selected=-1;
      function resultFor(chunk) {{ return resultByKey.get(chunk.chunkId)||resultByKey.get(chunk.chunkType)||null; }}
      function stateClass(status) {{ return status==='PASS'?'pass':status==='FAIL'?'fail':'review'; }}
      function stateLabel(status) {{ return status==='PASS'?'通过':status==='FAIL'?'失败':status==='REVIEW'?'待复核':'已分发'; }}
      function stateColor(chunk,result) {{ if(chunk.ignore) return ['rgba(120,130,150,.12)','#8d96aa']; if(result?.status==='FAIL') return ['rgba(212,73,85,.16)','#d44955']; if(result?.status==='REVIEW') return ['rgba(197,123,8,.16)','#c57b08']; return ['rgba(21,149,112,.13)','#159570']; }}
      function draw() {{ ctx.clearRect(0,0,canvas.width,canvas.height); ctx.drawImage(image,0,0); chunks.forEach((chunk,index)=>{{ const rect=canvasBox(chunk.bbox||{{}},canvas.width,canvas.height); const active=index===selected; const colors=stateColor(chunk,resultFor(chunk)); ctx.fillStyle=active?'rgba(56,88,233,.18)':colors[0]; ctx.strokeStyle=active?'#3858e9':colors[1]; ctx.lineWidth=Math.max(2,canvas.width/900); ctx.fillRect(rect.left,rect.top,rect.width,rect.height); ctx.strokeRect(rect.left,rect.top,rect.width,rect.height); ctx.font='600 '+Math.max(12,canvas.width/90)+'px sans-serif'; ctx.fillStyle=ctx.strokeStyle; ctx.fillText(String(index+1),rect.left+5,rect.top+Math.max(16,canvas.width/70)); }}); }}
      function select(index) {{ selected=index; draw(); [...list.children].forEach((item,itemIndex)=>item.classList.toggle('active',itemIndex===index)); }}
      chunks.forEach((chunk,index)=>{{ const result=resultFor(chunk); const item=document.createElement('div'); item.className='dispatch-item'+(chunk.ignore?' ignored':''); const head=document.createElement('div'); head.className='dispatch-item-head'; const title=document.createElement('span'); title.textContent=(index+1)+'. '+(chunk.chunkType||chunk.chunkId||'未命名区域'); const state=document.createElement('span'); state.className='chip '+(chunk.ignore?'review':stateClass(result?.status)); state.textContent=chunk.ignore?'忽略':stateLabel(result?.status); head.append(title,state); const meta=document.createElement('div'); meta.className='dispatch-item-meta'; meta.textContent=(chunk.chunkId||'-')+' · readingOrder '+(chunk.readingOrder??'-'); const rationale=document.createElement('div'); rationale.className='dispatch-item-meta'; rationale.textContent=chunk.rationale||'无分发说明'; item.append(head,meta,rationale); if(result) {{ const actual=document.createElement('div'); actual.className='dispatch-item-result'; actual.textContent='实际：'+(result.actualText||result.recognizedText||'-'); const reason=document.createElement('div'); reason.className='dispatch-item-meta'; reason.textContent='依据：'+(result.decisionReason||'-'); item.append(actual,reason); }} item.addEventListener('click',()=>select(index)); list.appendChild(item); }});
      canvas.addEventListener('click',(event)=>{{ const rect=canvas.getBoundingClientRect(); const x=(event.clientX-rect.left)*canvas.width/rect.width; const y=(event.clientY-rect.top)*canvas.height/rect.height; const index=chunks.findIndex(chunk=>{{ const box=canvasBox(chunk.bbox||{{}},canvas.width,canvas.height); return x>=box.left&&x<=box.left+box.width&&y>=box.top&&y<=box.top+box.height; }}); if(index>=0) select(index); }}); draw(); setCanvasStatus(chunks.length+' 个分发区域','pass');
    }}
    async function loadDispatchCanvas() {{ const canvasData=REPORT_DATA.canvas||{{}}; if(!canvasData.available) {{ setCanvasStatus('暂无画布','review'); return; }} try {{ const [imageResponse,layoutResponse]=await Promise.all([fetch(canvasData.sourceUrl),fetch(canvasData.layoutUrl)]); if(!imageResponse.ok||!layoutResponse.ok) throw new Error('artifact load failed'); const blob=await imageResponse.blob(); const image=new Image(); image.onload=()=>layoutResponse.json().then(layout=>initDispatchCanvas(image,layout)); image.src=URL.createObjectURL(blob); }} catch(error) {{ setCanvasStatus('加载失败','fail'); }} }}
    loadDispatchCanvas();
  </script>
</body>
</html>"""


def _build_canvas_config(artifacts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """只暴露画布所需 artifact 标识，原图和布局内容仍通过受控路由读取。"""

    source = next((item for item in artifacts if item.get("stageName") == "source_file"), None)
    layout = next((item for item in artifacts if item.get("stageName") == "page_layout_plan"), None)
    source_id = str(source.get("artifactId")) if source and source.get("artifactId") else None
    layout_id = str(layout.get("artifactId")) if layout and layout.get("artifactId") else None
    return {
        "available": bool(source_id and layout_id),
        "sourceArtifactId": source_id,
        "layoutArtifactId": layout_id,
        "sourceUrl": f"./artifacts/{source_id}/content" if source_id else None,
        "layoutUrl": f"./artifacts/{layout_id}/content" if layout_id else None,
    }


def _build_steps(task: Mapping[str, Any], verification: Mapping[str, Any], artifacts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = [{"name": "输入任务", "status": "PASS", "summary": f"{task.get('taskKind') or '任务'} 已创建", "details": []}]
    artifact_stage_names: set[str] = set()
    for artifact in artifacts:
        stage_name = str(artifact.get("stageName") or "artifact")
        artifact_stage_names.add(stage_name)
        summary = _mapping(artifact.get("summary"))
        raw_status = str(summary.get("status") or "PASS")
        steps.append(
            {
                "name": _STAGE_LABELS.get(stage_name, stage_name),
                "stageName": stage_name,
                "status": _normalize_step_status(raw_status),
                "summary": _artifact_summary_text(artifact, summary),
                "details": [f"{key}: {_brief_value(value)}" for key, value in list(summary.items())[:8]],
            }
        )

    transcription = _mapping(task.get("transcription"))
    if transcription and not artifact_stage_names.intersection({"normalize", "page_layout_plan", "block_split_execute", "block_provider_matrix"}):
        blocks = transcription.get("blocks") or []
        stages = transcription.get("executedStages") or []
        steps.append({"name": "文字识别", "status": "PASS", "summary": f"识别 {len(blocks)} 个文本块，执行 {len(stages)} 个阶段", "details": stages})
    if verification and not artifact_stage_names.intersection({"agent_verification_result", "verification_result"}):
        summary = _mapping(verification.get("summary"))
        steps.append({"name": "语义核对", "status": str(verification.get("status") or "REVIEW"), "summary": f"检查 {summary.get('checkedFieldCount', 0)} 个字段，{_status_label(str(verification.get('status') or 'REVIEW'))}", "details": [item.get("fieldKey") for item in verification.get("items", []) if isinstance(item, Mapping)]})
    visual = _mapping(verification.get("visualEvidence") or verification.get("visualComparison"))
    if visual and not artifact_stage_names.intersection({"verification_overlay", "verification_overlay_image", "visual_evidence"}):
        steps.append({"name": "视觉证据", "status": "PASS" if visual.get("evidenceLevel") in {"DETERMINISTIC", "PROFILE_ASSISTED"} else "REVIEW", "summary": f"证据等级：{visual.get('evidenceLevel') or 'UNRESOLVED'}", "details": [f"未知字形 {visual.get('unknownGlyphCount', 0)}", f"歧义字形 {visual.get('ambiguousGlyphCount', 0)}"]})
    error = _mapping(task.get("error"))
    if error:
        steps.append({"name": "执行异常", "status": "FAIL", "summary": str(error.get("message") or "任务执行失败"), "details": [str(error.get("code") or "unknown_error")]})
    return steps


def _artifact_summary_text(artifact: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    provider = str(artifact.get("providerName") or "系统")
    if not summary:
        return f"{provider} 已完成该阶段"
    key, value = next(iter(summary.items()))
    return f"{provider} · {key}: {_brief_value(value)}"


def _brief_value(value: Any) -> str:
    if isinstance(value, (dict, list)):
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    else:
        text = str(value)
    return text if len(text) <= 80 else f"{text[:77]}…"


def _normalize_step_status(status: str) -> str:
    normalized = status.upper()
    if normalized in {"PASS", "SUCCEEDED", "SUCCESS", "COMPLETED", "OK"}:
        return "PASS"
    if normalized in {"FAIL", "FAILED", "ERROR"}:
        return "FAIL"
    return "REVIEW"


def _build_key_results(task: Mapping[str, Any], verification: Mapping[str, Any], report: Mapping[str, Any], status: str) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    source = verification or report
    for item in source.get("items", []):
        if not isinstance(item, Mapping):
            continue
        item_status = str(item.get("status") or "REVIEW")
        results.append({"status": item_status, "title": str(item.get("fieldKey") or "未命名字段"), "detail": str(item.get("decisionReason") or item.get("actualText") or "无额外说明")})
    error = _mapping(task.get("error"))
    if error:
        results.append({"status": "FAIL", "title": str(error.get("code") or "执行异常"), "detail": str(error.get("message") or "任务执行失败")})
    if not results and status:
        results.append({"status": status, "title": "任务状态", "detail": _status_label(status)})
    return results


def _render_step(step: Mapping[str, Any], index: int) -> str:
    status = str(step.get("status") or "REVIEW")
    details = "、".join(html.escape(str(item)) for item in step.get("details", [])[:8])
    return f'<div class="step"><div class="step-dot {_status_class(status)}">{index}</div><div><div class="step-head"><h3>{html.escape(str(step.get("name") or "步骤"))}</h3><span class="chip {_status_class(status)}">{html.escape(_status_label(status))}</span></div><p class="step-summary">{html.escape(str(step.get("summary") or ""))}</p>{f"<p class=\"muted\">{details}</p>" if details else ""}</div></div>'


def _render_key_result(item: Mapping[str, Any]) -> str:
    status = str(item.get("status") or "REVIEW")
    return f'<div class="result"><strong><span class="chip {_status_class(status)}">{html.escape(_status_label(status))}</span> {html.escape(str(item.get("title") or "结论"))}</strong><span class="muted">{html.escape(str(item.get("detail") or ""))}</span></div>'


def _render_artifact(item: Mapping[str, Any]) -> str:
    stage = str(item.get("stageName") or "artifact")
    summary = item.get("summary") if isinstance(item.get("summary"), Mapping) else {}
    return f'<details><summary>{html.escape(_STAGE_LABELS.get(stage, stage))} <span class="muted">· {html.escape(str(item.get("providerName") or ""))}</span></summary><p class="muted">{html.escape(str(item.get("contentType") or ""))} · {html.escape(str(item.get("storageUri") or ""))}</p><pre>{html.escape(json.dumps(summary, ensure_ascii=False, indent=2, default=str))}</pre></details>'


def _render_fields(raw: Mapping[str, Any]) -> str:
    verification = _mapping(raw.get("verification"))
    items = verification.get("items", [])
    if not items:
        return '<div class="empty">暂无字段明细</div>'
    rows = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        status = str(item.get("status") or "REVIEW")
        rows.append(f'<tr><td>{html.escape(str(item.get("fieldKey") or "-"))}</td><td>{html.escape(str(item.get("expectedText") or "-"))}</td><td>{html.escape(str(item.get("actualText") or item.get("recognizedText") or "-"))}</td><td><span class="chip {_status_class(status)}">{html.escape(_status_label(status))}</span></td><td class="diff">{html.escape(str(item.get("decisionReason") or "-"))}</td></tr>')
    return f'<div class="table-wrap"><table><thead><tr><th>字段</th><th>期望</th><th>实际</th><th>状态</th><th>判断依据</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _render_chart(overview: Mapping[str, Any]) -> str:
    total = max(_number(overview.get("checkedFieldCount")), 1)
    segments = []
    for key, cls in (("passCount", "pass"), ("failCount", "fail"), ("reviewCount", "review")):
        value = _number(overview.get(key))
        if value:
            segments.append(f'<span class="{cls}" style="width:{value / total * 100:.2f}%" title="{key}: {value}"></span>')
    return f'<div class="bar">{"".join(segments) or "<span class=review style=width:100%></span>"}</div>'


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _number(value: Any) -> int:
    try:
        return max(int(value or 0), 0)
    except (TypeError, ValueError):
        return 0


def _duration_ms(start: Any, finish: Any) -> int | None:
    if not start or not finish:
        return None
    try:
        left = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
        right = datetime.fromisoformat(str(finish).replace("Z", "+00:00"))
        return max(int((right - left).total_seconds() * 1000), 0)
    except ValueError:
        return None


def _duration_text(duration_ms: int | None) -> str:
    if duration_ms is None:
        return "耗时待定"
    return f"耗时 {duration_ms / 1000:.1f}s"


def _status_label(status: str) -> str:
    return _STATUS_LABELS.get(status.upper(), status)


def _status_class(status: str) -> str:
    return {"PASS": "pass", "SUCCEEDED": "pass", "FAIL": "fail", "FAILED": "fail"}.get(status.upper(), "review")


def _status_bg(status: str) -> str:
    return {"pass": "#e6f6f0", "fail": "#fcebed"}.get(_status_class(status), "#fff4df")


def _status_fg(status: str) -> str:
    return {"pass": "#159570", "fail": "#d44955"}.get(_status_class(status), "#c57b08")
