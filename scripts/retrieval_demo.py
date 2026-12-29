#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最小检索演示：问句 -> 关键词 -> 打分排序。

纯标准库、零依赖。语料为脱敏改写后的示例，只用来演示排序链路，
不代表任何真实聊天记录。

用法：
    python3 scripts/retrieval_demo.py "上次说的那个住处后来怎么定的"
    python3 scripts/retrieval_demo.py --raw "上次说的那个住处后来怎么定的"
    python3 scripts/retrieval_demo.py --k 3 "咖啡"

对比要点（对应 README 第 4 节）：
    直接把整句问句丢进检索（--raw），"上次/说的/后来" 这类词没有区分度，
    这条示例里“住处”没有以原词出现，整句查询没有结果；
    先抽关键词、再做同义词扩展，同一个问题就能命中文档。
"""

import argparse
import math
import sys
import re

# 脱敏改写后的示例语料：(id, 文本, 来源标签)
CORPUS = [
    ("m01", "周末去看了新租的房子，采光不错，就是离地铁远了点", "life"),
    ("m02", "决定把车票改签到周五晚上，这样能多待半天", "life"),
    ("m03", "写了三章小说大纲，主角的职业还没定", "work"),
    ("m04", "咖啡只剩半袋，下次记得买浅烘", "life"),
    ("m05", "相机镜头想换 35mm，预算先控制在两千以内", "life"),
    ("m06", "广州那边在下雨，出门记得带伞", "life"),
    ("m07", "把旧电脑的硬盘拆下来做备份盘", "proc"),
    ("m08", "晚上十点之后不再喝咖啡，最近睡不好", "life"),
    ("m09", "星图的粒子颜色按来源分，亮度按权重衰减", "work"),
    ("m10", "写入门控要求每条候选记忆都带证据", "work"),
    ("m11", "检索改成先抽关键词再排序", "work"),
    ("m12", "半衰期设成 7 天，重要的条目手动钉住", "work"),
    ("m13", "换窗口前先写交接，不然新窗口会重复问同一个问题", "proc"),
    ("m14", "记账发现这个月外卖花太多，下个月自己做饭", "life"),
]

# 问句里出现、但没有检索价值的虚词与口头语
STOP_WORDS = {
    "上次", "说的", "那个", "后来", "怎么", "定的", "什么", "现在",
    "一下", "已经", "我们", "那个", "这个", "然后", "还是", "就是",
    "的话", "到底", "有没", "没有", "之后", "之前", "怎样", "如何",
    "是不是", "记不", "记得", "来着", "那个", "事情",
}

# 极小的同义词表：演示「抽词 + 扩展」，不是通用词库
SYNONYMS = {
    "住处": ["房子", "租房"],
    "租": ["租房", "房子"],
    "房": ["房子"],
    "车票": ["改签"],
    "咖啡": ["浅烘"],
    "镜头": ["相机", "35mm"],
    "星图": ["粒子", "星系"],
    "门控": ["证据", "候选"],
    "检索": ["关键词", "排序"],
    "交接": ["窗口"],
    "衰减": ["权重", "半衰期"],
}

WORD_RE = re.compile(r"[0-9a-zA-Z]+")


def tokenize(text):
    """中文按 2-gram、英文/数字按词切，返回 token 集合。"""
    tokens = set()
    for word in WORD_RE.findall(text.lower()):
        tokens.add(word)
    # 只在连续的汉字段内切分，避免跨标点、英文或数字造词。
    for segment in re.findall(r"[\u4e00-\u9fff]+", text):
        for i in range(len(segment) - 1):
            tokens.add(segment[i:i + 2])
    return tokens


def extract_keywords(question, *, expand=True):
    """剔除口头语，再按需扩展。单字只允许通过词表映射为可索引词。"""
    text = question
    for word in sorted(STOP_WORDS, key=lambda w: (-len(w), w)):
        text = text.replace(word, "|")
    keys = set()
    for chunk in re.split(r"[|，。！？、,.!?的了吗呢啊吧\s]+", text):
        if len(chunk) >= 2:
            keys.add(chunk)
        if expand:
            keys.update(SYNONYMS.get(chunk, ()))
    return keys


def build_index(corpus=CORPUS):
    """保存倒排表和每篇文档的长度、标签、正文。"""
    postings = {}
    docs = {}
    for doc_id, text, tag in corpus:
        if doc_id in docs:
            raise ValueError(f"重复的文档 ID {doc_id}")
        tokens = tokenize(text)
        docs[doc_id] = (len(tokens), tag, text)
        for token in tokens:
            postings.setdefault(token, set()).add(doc_id)
    return postings, docs


def score(query_tokens, postings, docs):
    """只访问命中的倒排列表，按原有的 IDF 和文档长度公式打分。"""
    totals = {}
    for token in sorted(set(query_tokens)):
        matches = postings.get(token)
        if not matches:
            continue
        df = len(matches)
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for doc_id in matches:
            totals[doc_id] = totals.get(doc_id, 0.0) + idf

    results = []
    for doc_id, total in totals.items():
        length, tag, text = docs[doc_id]
        results.append((round(total / (1.0 + length / 40.0), 3), doc_id, tag, text))
    results.sort(key=lambda row: (-row[0], row[1]))
    return results


def query_tokens(question, mode):
    if mode == "raw":
        return tokenize(question)
    if mode not in ("keywords", "expanded"):
        raise ValueError(f"未知模式 {mode}")
    keys = extract_keywords(question, expand=mode == "expanded")
    return {tok for key in keys for tok in tokenize(key)}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="问句 -> 关键词 -> 打分排序 的最小演示")
    parser.add_argument("question", help="要检索的问题")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--keywords", action="store_true", help="仅抽词，不做同义扩展")
    modes.add_argument("--raw", action="store_true", help="不做关键词抽取，整句扔进去（对照组）")
    parser.add_argument("--k", type=int, default=5, help="返回条数，默认 5")
    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k 必须大于 0")
    mode = "raw" if args.raw else "keywords" if args.keywords else "expanded"
    if mode != "raw":
        keys = extract_keywords(args.question, expand=mode == "expanded")
        print("抽取到的查询词：" + "、".join(sorted(keys)) if keys else "（没抽到有效查询词）")
    results = score(query_tokens(args.question, mode), *build_index())[:args.k]
    print("模式：" + {"raw": "原句直查", "keywords": "仅抽词", "expanded": "抽词 + 同义扩展"}[mode])
    if not results:
        print("没有匹配的记忆。")
        return
    for rank, (s, doc_id, tag, text) in enumerate(results, 1):
        print(f"{rank}. [{doc_id}/{tag}] score={s}  {text}")


if __name__ == "__main__":
    main()
