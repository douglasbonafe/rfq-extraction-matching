"""Command line: `rfq generate`, `rfq eval`, `rfq match <file>`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .generate import generate


def _ensure_data(data: Path) -> None:
    if not (data / "gold.jsonl").exists():
        print(f"generating synthetic data in {data}/ ...", file=sys.stderr)
        print(json.dumps(generate(data)), file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="rfq", description="RFQ line-item extraction and catalog matching")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="(re)generate the synthetic catalog, RFQs and gold labels")
    g.add_argument("--data", type=Path, default=Path("data"))
    e = sub.add_parser("eval", help="run the eval harness and write reports/eval_report.md")
    e.add_argument("--data", type=Path, default=Path("data"))
    e.add_argument("--out", type=Path, default=Path("reports"))
    e.add_argument("--llm", action="store_true", help="use the live LLM path (needs RFQ_LLM_PROVIDER + key)")
    m = sub.add_parser("match", help="extract and match one RFQ file")
    m.add_argument("file", type=Path)
    m.add_argument("--data", type=Path, default=Path("data"))
    m.add_argument("--threshold", type=float, default=0.6)
    args = ap.parse_args(argv)

    if args.cmd == "generate":
        print(json.dumps(generate(args.data)))
        return 0

    _ensure_data(args.data)
    if args.cmd == "eval":
        from .evaluate import run_eval

        reranker = extractor = None
        if args.llm:
            from .llm import LLMExtractor, LLMReranker, make_client

            client = make_client()
            if client is None:
                print("--llm needs RFQ_LLM_PROVIDER=anthropic (see .env.example)", file=sys.stderr)
                return 2
            reranker, extractor = LLMReranker(client), LLMExtractor(client)
        report = run_eval(args.data, args.out, llm_reranker=reranker, llm_extractor=extractor)
        args.out.mkdir(parents=True, exist_ok=True)
        name = "eval_report_llm.md" if args.llm else "eval_report.md"
        (args.out / name).write_text(report)
        print(report)
        print(f"wrote {args.out / name}, {args.out / 'review_queue_test.json'}, "
              f"{args.out / 'review_queue_test.csv'}", file=sys.stderr)
        return 0

    from .evaluate import Pipeline
    from .match import route

    from .extract import detect_customer, parse_line_items, read_document

    pipe = Pipeline(args.data)
    text = read_document(args.file)

    customer = detect_customer(text, pipe.customers)
    print(f"customer: {customer}")
    for item in parse_line_items(text):
        r = pipe.matcher.match(item, customer)
        p = pipe.matcher.by_sku.get(r.prediction)
        label = f"{r.prediction} {p.mfr_pn} | {p.description}" if p else r.prediction
        print(f"[{route(r, args.threshold):11}] conf={r.confidence:.2f} qty={item.qty} {item.uom}  "
              f"{item.raw_text!r}\n      -> {label}\n         {r.reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
