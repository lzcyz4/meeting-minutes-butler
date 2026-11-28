"""生成标注复核页面（单文件 HTML，本地双击即可用，无需服务器）。

读 `data/annotation/real_meeting_annotated.jsonl`，把每句与实体跨度内嵌进 HTML；
页面内可「框选文字 → 点类型按钮」新增实体、「点实体」删除，逐句标记已复核，
最后导出 JSON（交给 `merge_reviewed_annotation.py` 合并回标注集）。

用法：python evaluation/make_review_page.py
输出：evaluation/annotation_review.html
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meeting_butler.annotation.design import ELEMENT_ENTITY_TYPES, TaggedSample

CORPUS = ROOT / "data" / "annotation" / "real_meeting_annotated.jsonl"
OUTPUT = ROOT / "evaluation" / "annotation_review.html"

SPEC = """复核要点（按 annotation/design.py 规范）
1. 只标「能执行的任务」：动作核心 + 必要宾语；不含时间/人称/语气词。
2. PERSON 必须是有名有姓的自然人；职务（总经理）、部门、泛称（大家/领导）不标。
3. TIME 用原文表面形式（如「下周五前」），不做日期换算。
4. 拿不准就标 O（宁漏不错）——漏标可由人工补录，错标会污染确认队列。
5. 句子属于讨论/评价/寒暄、没有可执行任务时，保持全 O。
操作：框选文字 → 点 TASK/PERSON/TIME 添加；点已高亮的字 → 删除该实体；「撤销」回退上一步。
"""

HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>真实会议转写标注复核</title>
<style>
  :root { --task:#ffe9a8; --person:#c9e7ff; --time:#d6f5d6; --ink:#1f2937; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:"Microsoft YaHei",system-ui,sans-serif; color:var(--ink);
         background:#f6f7f9; display:flex; height:100vh; }
  aside { width:300px; border-right:1px solid #e3e6ea; background:#fff; display:flex;
          flex-direction:column; }
  aside header { padding:12px 14px; border-bottom:1px solid #e3e6ea; font-weight:600; }
  #progress { padding:8px 14px; font-size:13px; color:#4b5563; border-bottom:1px solid #eef0f3; }
  #list { overflow:auto; flex:1; }
  .item { padding:8px 14px; border-bottom:1px solid #f1f3f5; cursor:pointer; font-size:13px;
          display:flex; gap:8px; align-items:center; }
  .item:hover { background:#f3f6fb; }
  .item.active { background:#e8f0fe; }
  .dot { width:8px; height:8px; border-radius:50%; background:#cbd5e1; flex:none; }
  .dot.ok { background:#16a34a; }
  .idx { color:#94a3b8; width:26px; flex:none; }
  .txt { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  main { flex:1; display:flex; flex-direction:column; }
  main header { padding:10px 18px; background:#fff; border-bottom:1px solid #e3e6ea;
                display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  button { border:1px solid #cbd5e1; background:#fff; border-radius:8px; padding:6px 12px;
           cursor:pointer; font-size:13px; }
  button:hover { background:#f1f5f9; }
  button.primary { background:#2563eb; color:#fff; border-color:#2563eb; }
  button.danger { color:#b91c1c; }
  #status { margin-left:auto; font-size:13px; color:#4b5563; }
  #sentence { margin:22px 26px 10px; padding:22px; background:#fff; border-radius:12px;
              border:1px solid #e3e6ea; font-size:22px; line-height:1.9; min-height:120px; }
  .c { position:relative; }
  .c.ent { border-radius:2px; }
  .c.TASK { background:var(--task); }
  .c.PERSON { background:var(--person); }
  .c.TIME { background:var(--time); }
  .c.start { border-left:2px solid #94a3b8; }
  #legend { margin:0 26px; font-size:12px; color:#64748b; display:flex; gap:16px; }
  .chip { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:4px; }
  #spans { margin:10px 26px; font-size:13px; color:#334155; }
  #spans code { background:#eef2f7; padding:1px 6px; border-radius:6px; margin-right:6px; }
  #spec { margin:14px 26px 24px; padding:14px 16px; background:#fff; border:1px dashed #cbd5e1;
          border-radius:10px; font-size:13px; line-height:1.7; white-space:pre-wrap; color:#475569; }
</style>
</head>
<body>
<aside>
  <header>标注复核 · 46 条</header>
  <div id="progress"></div>
  <div id="list"></div>
</aside>
<main>
  <header>
    <button onclick="go(-1)">← 上一句</button>
    <button onclick="go(1)">下一句 →</button>
    <span style="width:8px"></span>
    <button class="primary" onclick="add('TASK')">标记 TASK</button>
    <button onclick="add('PERSON')">标记 PERSON</button>
    <button onclick="add('TIME')">标记 TIME</button>
    <button onclick="undo()">撤销</button>
    <button onclick="toggleReviewed()" id="reviewBtn">标记已复核</button>
    <button onclick="exportJSON()">导出复核结果</button>
    <button class="danger" onclick="resetAll()">清空本地进度</button>
    <span id="status"></span>
  </header>
  <div id="sentence"></div>
  <div id="legend">
    <span><i class="chip" style="background:var(--task)"></i>TASK 任务</span>
    <span><i class="chip" style="background:var(--person)"></i>PERSON 负责人</span>
    <span><i class="chip" style="background:var(--time)"></i>TIME 截止时间</span>
  </div>
  <div id="spans"></div>
  <div id="spec">__SPEC__</div>
</main>
<script>
const DATA = __DATA__;
const KEY = 'annotation_review_v1';
let state = JSON.parse(localStorage.getItem(KEY) || '{}');
let current = 0;
const history = {};

function spansOf(i){ return state[i] ? state[i].spans : DATA[i].spans; }
function reviewedOf(i){ return !!(state[i] && state[i].reviewed); }
function ensure(i){ state[i] = state[i] || {spans: JSON.parse(JSON.stringify(DATA[i].spans)), reviewed:false}; }

function esc(ch){ return ch.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }

function renderList(){
  const list = document.getElementById('list');
  list.innerHTML = DATA.map((s,i)=>{
    const cls = (i===current?'active ':'') + 'item';
    const ok = reviewedOf(i) ? 'ok' : '';
    return `<div class="${cls}" onclick="jump(${i})">
      <span class="dot ${ok}"></span><span class="idx">${i+1}</span>
      <span class="txt">${esc(s.text).slice(0,26)}</span></div>`;
  }).join('');
  const done = DATA.filter((s,i)=>reviewedOf(i)).length;
  document.getElementById('progress').textContent = `已复核 ${done} / ${DATA.length}`;
  const active = list.children[current];
  if (active) active.scrollIntoView({block:'nearest'});
}

function render(){
  const s = DATA[current];
  const spans = spansOf(current);
  const box = document.getElementById('sentence');
  box.innerHTML = Array.from(s.text).map((ch,k)=>`<span class="c" data-p="${k}">${esc(ch)}</span>`).join('');
  const starts = new Set();
  spans.forEach(([a,b,t])=>{
    starts.add(a+'|'+t);
    for(let k=a;k<b;k++){
      const el = box.querySelector(`[data-p="${k}"]`);
      if(el){ el.classList.add('ent', t); if(k===a) el.classList.add('start'); }
    }
  });
  document.getElementById('spans').innerHTML = spans.length
    ? spans.map(([a,b,t],j)=>`<code>${t}「${esc(s.text.slice(a,b))}」</code>`).join('')
    : '<span style="color:#94a3b8">本条无实体（全 O）</span>';
  document.getElementById('reviewBtn').textContent = reviewedOf(current) ? '取消已复核' : '标记已复核';
  document.getElementById('status').textContent = `第 ${current+1} / ${DATA.length} 条`;
  renderList();
}

function jump(i){ current = Math.max(0, Math.min(DATA.length-1, i)); render(); }
function go(d){ jump(current + d); }

function pushHistory(){
  history[current] = history[current] || [];
  history[current].push(JSON.stringify(spansOf(current)));
}

function add(type){
  const sel = window.getSelection();
  if(!sel || sel.isCollapsed){ alert('请先用鼠标框选要标注的文字'); return; }
  const box = document.getElementById('sentence');
  const chars = [...box.querySelectorAll('.c')];
  const hit = chars.filter(el=>sel.containsNode(el, true)).map(el=>+el.dataset.p);
  if(!hit.length){ alert('选区不在句子上'); return; }
  const a = Math.min(...hit), b = Math.max(...hit) + 1;
  const s = DATA[current];
  const spans = JSON.parse(JSON.stringify(spansOf(current)));
  const kept = spans.filter(([x,y,t])=> y<=a || x>=b);   // 与新区间重叠的旧实体被替换
  kept.push([a,b,type]);
  kept.sort((p,q)=>p[0]-q[0]);
  pushHistory();
  ensure(current); state[current].spans = kept; save(); render();
  const label = type + '「' + s.text.slice(a,b) + '」';
  document.getElementById('status').textContent = '已添加 ' + label;
}

function removeAt(pos){
  const spans = spansOf(current);
  const idx = spans.findIndex(([a,b])=> pos>=a && pos<b);
  if(idx < 0) return;
  pushHistory();
  const kept = JSON.parse(JSON.stringify(spans));
  kept.splice(idx,1);
  ensure(current); state[current].spans = kept; save(); render();
}

function undo(){
  const stack = history[current];
  if(!stack || !stack.length){ alert('没有可撤销的操作'); return; }
  const prev = stack.pop();
  ensure(current); state[current].spans = JSON.parse(prev); save(); render();
}

function toggleReviewed(){
  ensure(current);
  state[current].reviewed = !state[current].reviewed;
  save(); render();
  if(state[current].reviewed) go(1);
}

function save(){ localStorage.setItem(KEY, JSON.stringify(state)); }

function exportJSON(){
  const out = {version:1, generator:'annotation_review.html',
    samples: DATA.map((s,i)=>({i, spans: spansOf(i), reviewed: reviewedOf(i)}))};
  const blob = new Blob([JSON.stringify(out, null, 1)], {type:'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'reviewed_annotation.json';
  a.click();
}

function resetAll(){
  if(!confirm('确定清空本地复核进度？导出的文件不受影响。')) return;
  state = {}; localStorage.removeItem(KEY); render();
}

document.getElementById('sentence').addEventListener('click', (ev)=>{
  const el = ev.target.closest('.c.ent');
  if(el) removeAt(+el.dataset.p);
});

render();
</script>
</body>
</html>
"""


def main() -> int:
    samples: list[TaggedSample] = []
    with open(CORPUS, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                samples.append(TaggedSample.from_json(json.loads(line)))
    payload = [
        {
            "i": index,
            "text": sample.text,
            "spans": [[span.start, span.end, span.entity] for span in sample.spans],
        }
        for index, sample in enumerate(samples)
    ]
    data_json = json.dumps(payload, ensure_ascii=False)
    html = HTML.replace("__SPEC__", SPEC).replace("__DATA__", data_json)
    OUTPUT.write_text(html, encoding="utf-8")
    print(f"已生成复核页面：{OUTPUT}（{len(samples)} 条）")
    print(f"用浏览器打开：file:///{OUTPUT.as_posix()}")
    print("复核完成后点「导出复核结果」，再用 merge_reviewed_annotation.py 合并。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
