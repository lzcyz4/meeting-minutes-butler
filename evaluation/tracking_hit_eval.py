"""评估 — 跨会议追踪「命中情况」实测（对应开题报告研究内容 4 的考核指标）。

开题报告「三、研究内容 4」要求「实测…跨会议追踪的命中情况」，本脚本用**构造的
关联会议评测集**验证 ``tracking.build_review_report`` 的回顾机制：

* 会议 A（上一次）写入若干待办（已完成 / 进行中 / 已逾期 / 待确认），
* 会议 B（本次）调用 ``build_review_report`` 生成「上次会议回顾」，
* 对照金标计算 **回顾精确率 / 召回率 / F1**、**状态判定准确率** 与 **溯源完整率**。

⚠️ 口径声明：评测集为**构造数据**（非真实会议人工标注），用于验证机制正确性；
真实场景的召回率还受上游抽取质量约束（OOV F1 0.8756，见 extraction_comparison）。

用法：
    python evaluation/tracking_hit_eval.py [--json evaluation/last_tracking.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from meeting_butler.domain import ActionItem, Base, Decision, Meeting, TranscriptSegment
from meeting_butler.repository import effective_status
from meeting_butler.tracking import build_review_report, trace_action

DB_PATH = ROOT / "data" / "eval_tracking.db"


def add_meeting(db, title: str, created_at: datetime) -> Meeting:
    meeting = Meeting(
        title=title, audio_path=None, processing_status="已完成",
        transcript="", summary="", source_type="file", sensitivity_level="L2",
        created_at=created_at,
    )
    db.add(meeting)
    db.flush()
    return meeting


def add_action(db, meeting: Meeting, *, task: str, owner: str, status: str,
               deadline: date | None = None, progress: int = 0,
               segment: TranscriptSegment | None = None) -> ActionItem:
    """写入一条「决策 + 待办」；``segment`` 用于溯源链路测试。"""
    decision = Decision(
        meeting_id=meeting.id,
        source_segment_id=segment.id if segment else None,
        content=f"决定：{task}",
        source_text=f"{owner}：{task}。",
        confirmed=True, extractor="bio", confidence=0.9,
        speaker=segment.speaker if segment else "SPK-1",
        generator_source="local", created_at=meeting.created_at,
    )
    db.add(decision)
    db.flush()
    action = ActionItem(
        decision_id=decision.id, content=task, owner=owner, deadline=deadline,
        status=status, category="执行", priority="中", risk_level="低",
        department="未指定", progress=progress,
    )
    db.add(action)
    db.flush()
    return action


def add_segment(db, meeting: Meeting, index: int, speaker: str, text: str) -> TranscriptSegment:
    segment = TranscriptSegment(
        meeting_id=meeting.id, sequence=index, start_time=f"00:{index * 10:02d}",
        end_time=f"00:{index * 10 + 10:02d}", text=text, segment_summary="",
        speaker=speaker, displayed=True, is_partial=False,
    )
    db.add(segment)
    db.flush()
    return segment


def score(report_open: list[dict], gold: dict[tuple[str, str], str]) -> dict:
    """按 (owner, task) 比对回顾条目与金标未闭环待办。"""
    recalled = {(item.get("owner", ""), item.get("task", "")) for item in report_open}
    gold_set = set(gold)
    hit = recalled & gold_set
    precision = len(hit) / len(recalled) if recalled else (1.0 if not gold_set else 0.0)
    recall = len(hit) / len(gold_set) if gold_set else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    status_ok = sum(
        1 for item in report_open
        if gold.get((item.get("owner", ""), item.get("task", ""))) == item.get("status")
    )
    status_accuracy = status_ok / len(recalled) if recalled else 1.0
    return {
        "gold_open": len(gold_set), "recalled": len(recalled), "hit": len(hit),
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "status_accuracy": round(status_accuracy, 4),
        "missed": sorted(gold_set - recalled), "spurious": sorted(recalled - gold_set),
    }


def edge_pass(name: str, ok: bool, detail: str) -> dict:
    return {"name": name, "passed": bool(ok), "detail": detail}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="跨会议追踪命中情况实测")
    parser.add_argument("--json", default=str(ROOT / "evaluation" / "last_tracking.json"))
    args = parser.parse_args(argv)

    if DB_PATH.exists():
        DB_PATH.unlink()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{DB_PATH}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    today = date.today()
    now = datetime.now()

    scenarios: list[dict] = []
    with Session() as db:
        # ---- S1 正常回顾：4 未闭环 + 2 已完成 ----
        prev1 = add_meeting(db, "S1 上次会议", now - timedelta(days=10))
        cur1 = add_meeting(db, "S1 本次会议", now - timedelta(days=9))
        plan1 = [
            ("整理供应商清单", "陈琳", "进行中", today + timedelta(days=3), 60),
            ("完成合同条款修订", "李娜", "待确认", today + timedelta(days=10), 0),
            ("提交灰度发布预案", "王强", "已完成", today + timedelta(days=5), 100),
            ("输出成本测算表", "赵敏", "进行中", today + timedelta(days=15), 30),
            ("发送会议纪要给客户", "周涛", "已完成", today - timedelta(days=2), 100),
            ("确认华东两家合作方主数据", "孙磊", "进行中", today + timedelta(days=7), 10),
        ]
        actions1 = []
        for index, (task, owner, status, deadline, progress) in enumerate(plan1):
            # 每条待办配一条来源片段，用于验证「待办→决策→片段→说话人」溯源链
            item_segment = add_segment(db, prev1, index, "SPK-1", f"{owner}：{task}。")
            actions1.append(add_action(
                db, prev1, task=task, owner=owner, status=status,
                deadline=deadline, progress=progress, segment=item_segment,
            ))
        db.commit()
        gold1 = {
            (owner, task): status
            for task, owner, status, _deadline, _progress in plan1 if status != "已完成"
        }
        report1 = build_review_report(db, cur1.id)
        scenarios.append({"scenario": "S1 正常回顾（6 条：4 未闭环 / 2 已完成）",
                          "expected_previous": prev1.title,
                          "previous_meeting_title": report1.previous_meeting_title,
                          "total": report1.total, **score(report1.open_items, gold1)})

        # ---- S2 逾期与已完成并存 ----
        prev2 = add_meeting(db, "S2 上次会议", now - timedelta(days=20))
        cur2 = add_meeting(db, "S2 本次会议", now - timedelta(days=19))
        plan2 = [
            ("跟进供应商报价", "陈琳", "进行中", today - timedelta(days=2), 40),   # 逾期
            ("归档会议录音", "王强", "已完成", today - timedelta(days=5), 100),     # 已完成，不回顾
            ("确认预算口径", "李娜", "待确认", None, 0),                          # 待确认
            ("准备演示环境", "赵敏", "进行中", today + timedelta(days=4), 20),      # 进行中
        ]
        for task, owner, status, deadline, progress in plan2:
            add_action(db, prev2, task=task, owner=owner, status=status,
                       deadline=deadline, progress=progress)
        db.commit()
        gold2 = {
            (owner, task): ("已逾期" if status != "已完成" and deadline and deadline < today else status)
            for task, owner, status, deadline, _progress in plan2 if status != "已完成"
        }
        report2 = build_review_report(db, cur2.id)
        scenarios.append({"scenario": "S2 逾期/已完成判定（4 条）",
                          "expected_previous": prev2.title,
                          "previous_meeting_title": report2.previous_meeting_title,
                          "total": report2.total, **score(report2.open_items, gold2)})

        # ---- S3 上次会议无待办 ----
        prev3 = add_meeting(db, "S3 上次会议（无待办）", now - timedelta(days=30))
        cur3 = add_meeting(db, "S3 本次会议", now - timedelta(days=29))
        db.commit()
        report3 = build_review_report(db, cur3.id)
        scenarios.append({"scenario": "S3 上次会议无待办", "total": report3.total,
                          "text_contains_hint": "未检索到" in report3.text,
                          "empty_ok": report3.total == 0})

        # ---- S4 当前会议为最早一场（无上次会议）→ 退化为全局回顾 ----
        earliest = add_meeting(db, "S4 最早会议", now - timedelta(days=40))
        later = add_meeting(db, "S4 后续会议", now - timedelta(days=35))
        add_action(db, later, task="补交风险清单", owner="周涛", status="进行中",
                   deadline=today + timedelta(days=2), progress=50)
        db.commit()
        report4 = build_review_report(db, earliest.id)
        scenarios.append({"scenario": "S4 无上次会议（全局回顾）",
                          "previous_meeting_title": report4.previous_meeting_title,
                          "fallback_ok": report4.previous_meeting_title == "（历史全部会议）",
                          "total": report4.total})

        # ---- 溯源：决策 → 来源片段 → 说话人 ----
        traces = []
        for action in actions1:
            trace = trace_action(db, action.id)
            traces.append({
                "action_id": action.id, "task": action.content,
                "has_source_text": bool(trace and trace.source_text),
                "has_speaker": bool(trace and trace.speaker),
                "has_start_time": bool(trace and trace.start_time),
                "meeting_title": trace.meeting_title if trace else "",
            })
        trace_ok = sum(1 for t in traces if t["has_source_text"] and t["has_speaker"] and t["has_start_time"])
        trace_rate = trace_ok / len(traces) if traces else 0.0

    engine.dispose()
    DB_PATH.unlink(missing_ok=True)   # 评测库用完即删，不污染项目数据

    normal = [s for s in scenarios if "f1" in s]
    total_recalled = sum(s["recalled"] for s in normal)
    total_hit = sum(s["hit"] for s in normal)
    total_gold = sum(s["gold_open"] for s in normal)
    aggregate = {
        "cases": len(normal),
        "recalled": total_recalled, "hit": total_hit, "gold_open": total_gold,
        "micro_precision": round(total_hit / total_recalled, 4) if total_recalled else 1.0,
        "micro_recall": round(total_hit / total_gold, 4) if total_gold else 1.0,
        "status_accuracy": round(sum(s["status_accuracy"] for s in normal) / len(normal), 4),
        "trace_success_rate": round(trace_rate, 4),
    }

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "protocol": "构造关联会议评测集（非真实会议人工标注）：上一次会议写入待办，"
                    "本次会议调用 build_review_report，按 (owner, task) 比对金标未闭环待办；"
                    "状态取 repository.effective_status（已完成不回顾；未完成且过期计为已逾期）。",
        "scenarios": scenarios,
        "aggregate": aggregate,
        "trace": {"sample": traces, "success_rate": round(trace_rate, 4)},
        "edge_cases": [
            edge_pass("S3 无待办时给出提示", scenarios[2].get("empty_ok", False) and scenarios[2].get("text_contains_hint", False),
                      f"total={scenarios[2]['total']}"),
            edge_pass("S4 无上次会议时退化为全局回顾", scenarios[3].get("fallback_ok", False),
                      f"title={scenarios[3].get('previous_meeting_title')}"),
        ],
    }

    Path(args.json).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print("| 场景 | 金标未闭环 | 回顾条目 | 命中 | 精确率 | 召回率 | F1 | 状态判定准确率 |")
    print("|---|---|---|---|---|---|---|---|")
    for item in normal:
        print(f"| {item['scenario']} | {item['gold_open']} | {item['recalled']} | {item['hit']} | "
              f"{item['precision']:.2%} | {item['recall']:.2%} | {item['f1']:.2%} | {item['status_accuracy']:.2%} |")
    print(f"\n**汇总**（{aggregate['cases']} 个正常场景）：micro 精确率 {aggregate['micro_precision']:.2%}、"
          f"召回率 {aggregate['micro_recall']:.2%}；状态判定准确率 {aggregate['status_accuracy']:.2%}；"
          f"**溯源完整率 {aggregate['trace_success_rate']:.2%}**")
    for case in result["edge_cases"]:
        print(f"- 边界用例「{case['name']}」：{'通过' if case['passed'] else '未通过'}（{case['detail']}）")
    print(f"\n结果已落盘：{args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
