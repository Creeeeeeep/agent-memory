"""生成离线检索对照表。自动模式只接收问句，标签只用于判分。"""
import argparse
import sys
from pathlib import Path

from retrieval_demo import CORPUS, build_index, query_tokens, score, tokenize

# 在原演示数据上增加易混淆的合成记录。第三列是来源，评分不看来源。
DOCUMENTS = CORPUS + [
    ("s01", "小组甲的读书会原定周三，在南楼集合", "calendar"),
    ("s02", "小组甲的读书会改到周六，地点换成西楼", "calendar"),
    ("s03", "小组乙的读书会仍在南楼，时间是周三", "calendar"),
    ("s04", "蓝队领到的相机需要周日归还", "work"),
    ("s05", "红队领到的相机需要周二归还", "work"),
    ("s06", "旧电脑原计划卖掉，后来放弃了这个方案", "life"),
    ("s07", "周五车站附近的餐厅暂停营业", "life"),
    ("s08", "卧室的台灯支持三档亮度", "life"),
]

# 问句、正确 ID、预设参考词。None 表示文档里没有答案。
# 参考词只供诊断，不参与自动模式的选词。
CASES = [
    ("那个住处，采光怎样", "m01", "房子 采光"),
    ("上次说的车票，改到哪天了", "m02", "车票 改签"),
    ("主角的职业定了吗", "m03", "主角 职业"),
    ("咖啡，下次买哪种烘焙", "m04", "浅烘"),
    ("镜头预算多少", "m05", "镜头 预算"),
    ("广州出门带什么", "m06", "广州 带伞"),
    ("旧电脑，最后拿硬盘做了什么", "m07", "硬盘 备份"),
    ("晚上几点不再喝咖啡", "m08", "晚上 咖啡"),
    ("星图，怎么区分颜色", "m09", "粒子 颜色"),
    ("写入门控需要什么", "m10", "证据"),
    ("现在检索怎么做", "m11", "关键词 排序"),
    ("半衰期设成多少天", "m12", "半衰期"),
    ("换窗口前为什么要先写交接", "m13", "窗口 交接"),
    ("下个月还点外卖吗", "m14", "外卖"),
    ("小组甲的读书会原定哪天", "s01", "小组甲 原定"),
    ("小组甲最后去哪里读书", "s02", "小组甲 改到"),
    ("小组乙读书会在哪", "s03", "小组乙"),
    ("蓝队什么时候还相机", "s04", "蓝队 相机"),
    ("红队领到的相机何时归还", "s05", "红队 相机"),
    ("台灯可以调几档", "s08", "台灯"),
    ("宠物医院怎么走", None, ""),
    ("今天的气温", None, ""),
    ("东京地铁的票价", None, ""),
    ("蓝队的相机是什么品牌", None, ""),
    ("上次买的咖啡多少钱", None, ""),
    ("小组丙的读书会在哪里", None, ""),
]
MODES = {"raw": "整句", "keywords": "仅抽词", "expanded": "抽词加扩展", "reference": "预设参考词"}


def evaluate():
    index = build_index(DOCUMENTS)
    rows = []
    for question, expected, reference in CASES:
        predictions = {}
        for mode in MODES:
            if mode == "reference":
                if expected is None:
                    continue
                tokens = tokenize(reference)
            else:
                tokens = query_tokens(question, mode)
            predictions[mode] = [row[1] for row in score(tokens, *index)[:5]]
        rows.append((question, expected, predictions))
    return rows


def metrics(rows, mode):
    positive = [(gold, preds[mode]) for _, gold, preds in rows if gold is not None]
    negative = [preds[mode] for _, gold, preds in rows if gold is None and mode in preds]
    first = sum(gold in ids[:1] for gold, ids in positive)
    top = sum(gold in ids[:5] for gold, ids in positive)
    return first, top, len(positive), sum(bool(ids) for ids in negative), len(negative)


def ratio(n, total):
    return f"{n}/{total} ({n / total:.1%})" if total else "—"


def report():
    rows = evaluate()
    lines = [
        "# 公开检索样例的逐题结果", "",
        "在仓库根目录执行 `python3 scripts/benchmark.py` 可生成本页。"
        "运行 `python3 scripts/benchmark.py --check` 可核对报告与当前代码是否一致。", "",
        f"共 {len(DOCUMENTS)} 条演示文档和 {len(rows)} 个固定问题。"
        "每道有答案题只标一个可直接回答的文档。无答案题只要返回了候选就记一次误召回。"
        "这里没有执行二次过滤或实际提示词注入。", "",
        "| 查询方式 | Hit@1 | Hit@5 | 无答案误召回 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for mode, name in MODES.items():
        first, top, n, wrong, m = metrics(rows, mode)
        lines.append(f"| {name} | {ratio(first, n)} | {ratio(top, n)} | {ratio(wrong, m)} |")
    lines.extend([
        "", "## 怎么读这张表", "",
        "- 三种自动模式使用相同的文档、中文二元组分词和打分公式。预设参考词按题编写，可能含答案线索，仅用于诊断。无答案题没有参考词。",
        "- 这是随代码维护的小规模回归集，词表与样例存在重合。没有做独立盲测，不能从这里推算真实聊天效果，也不能与历史 50 题直接比较。",
        "- 下一步可在独立事件上测试时间与主体约束，检查召回改善是否伴随更多误召回。",
        "", "## 前五名文档 ID", "",
        "按相关度降序。空结果与无答案标签用 — 表示。"
        "原始[示例语料](../scripts/retrieval_demo.py)和[附加语料与题目](../scripts/benchmark.py)均可查看。", "",
        "| 问题 | 正确 ID | " + " | ".join(MODES.values()) + " |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for question, gold, preds in rows:
        cells = [", ".join(preds.get(mode, [])) or "—" for mode in MODES]
        lines.append("| " + " | ".join([question, gold or "—", *cells]) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="核对仓库内的逐题报告")
    args = parser.parse_args()
    output = report()
    if args.check:
        target = Path(__file__).resolve().parents[1] / "docs" / "benchmark.md"
        if target.read_text(encoding="utf-8") != output:
            raise SystemExit("报告已变化，请复核后重新生成 docs/benchmark.md")
        print("检索评测与报告一致")
    else:
        print(output, end="")
