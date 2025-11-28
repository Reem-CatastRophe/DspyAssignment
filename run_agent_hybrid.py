import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

from agent.graph_hybrid import HybridRetailAgent
from agent.utils.type_parser import parse_answer
from agent.utils.metrics import EvalMetrics


def run_single_question(args) -> None:
    agent = HybridRetailAgent()
    start = time.time()
    result = agent.run(question=args.question, format_hint=args.format_hint or "str")
    latency = time.time() - start
    
    # Try to parse and validate
    parsed, is_valid, error = parse_answer(result["answer"], args.format_hint or "str")
    
    print("\n" + "="*60)
    print("QUESTION:", args.question)
    print("="*60)
    print(f"Answer: {result['answer']}")
    if parsed is not None:
        print(f"Parsed: {parsed}")
        print(f"Format Valid: {'YES' if is_valid else 'NO'}")
        if error:
            print(f"Parse Error: {error}")
    print(f"Route: {result['route']}")
    if result.get("sql"):
        print(f"SQL: {result['sql']}")
    print(f"Citations: {', '.join(result['citations'])}")
    if result.get("error"):
        print(f"Error: {result['error']}")
    print(f"Attempts: {result.get('attempts', 0)}")
    print(f"Latency: {latency:.2f}s")
    print("="*60 + "\n")


def run_eval(args) -> None:
    agent = HybridRetailAgent()
    path = Path(args.eval_file)
    lines = path.read_text(encoding="utf-8").strip().splitlines()

    metrics = EvalMetrics()
    outputs = []
    
    # Filter out empty lines and count valid questions
    valid_lines = [l.strip() for l in lines if l.strip()]
    total_questions = len(valid_lines)
    
    print("Running evaluation...\n")
    
    question_num = 0
    for line in valid_lines:
        question_num += 1
        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            print(f"\n⚠️  Skipping invalid JSON line: {line[:50]}... (Error: {e})")
            continue
        
        question = item["question"]
        fmt = item.get("format_hint", "str")
        qid = item.get("id", f"q{question_num}")
        
        # Determine question type from ID
        qtype = "unknown"
        if "rag_" in qid:
            qtype = "rag"
        elif "sql_" in qid:
            qtype = "sql"
        elif "hybrid_" in qid:
            qtype = "hybrid"
        
        print(f"[{question_num}/{total_questions}] {qid}...", end=" ", flush=True)
        
        start = time.time()
        res = agent.run(question=question, format_hint=fmt)
        latency = time.time() - start
        
        # Parse and validate format
        parsed, is_valid, parse_error = parse_answer(res["answer"], fmt)
        
        # Record metrics
        metrics.record(
            route=res.get("route", "unknown"),
            format_valid=is_valid,
            had_repair=res.get("attempts", 0) > 0,
            had_sql_error=bool(res.get("error")),
            latency=latency,
            question_type=qtype,
        )
        
        outputs.append(
            {
                "id": qid,
                "question": question,
                "format_hint": fmt,
                "answer": res["answer"],
                "parsed_answer": parsed,
                "format_valid": is_valid,
                "parse_error": parse_error,
                "route": res["route"],
                "sql": res["sql"],
                "citations": res["citations"],
                "error": res["error"],
                "attempts": res.get("attempts", 0),
                "latency_seconds": round(latency, 2),
            }
        )
        
        status = "✓" if is_valid else "✗"
        print(f"{status} ({latency:.2f}s)")
    
    # Print summary
    metrics.print_summary()
    
    # Save detailed results
    if args.output:
        output_path = Path(args.output)
        output_path.write_text(json.dumps(outputs, indent=2))
        print(f"\nDetailed results saved to: {output_path}")
    
    # Also print JSON for compatibility
    if not args.output or args.json:
        print("\n" + "="*60)
        print("DETAILED RESULTS (JSON)")
        print("="*60)
        print(json.dumps(outputs, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Retail Analytics Hybrid Agent (DSPy + LangGraph)")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_p = subparsers.add_parser("ask", help="Ask a single question")
    ask_p.add_argument("question", type=str, help="Natural language question")
    ask_p.add_argument("--format_hint", type=str, default="str", help="Expected answer format")

    eval_p = subparsers.add_parser("eval", help="Run eval over the bundled JSONL file")
    eval_p.add_argument(
        "--eval_file",
        type=str,
        default="sample_questions_hybrid_eval.jsonl",
        help="Path to JSONL eval file",
    )
    eval_p.add_argument(
        "--output",
        type=str,
        help="Save detailed results to JSON file",
    )
    eval_p.add_argument(
        "--json",
        action="store_true",
        help="Also print JSON results to stdout",
    )

    args = parser.parse_args()

    if args.command == "ask":
        run_single_question(args)
    elif args.command == "eval":
        run_eval(args)


if __name__ == "__main__":
    main()


