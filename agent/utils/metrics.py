"""Evaluation metrics and statistics tracking."""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class EvalMetrics:
    """Track evaluation metrics across multiple questions."""
    
    total: int = 0
    success: int = 0
    format_valid: int = 0
    format_invalid: int = 0
    repairs_needed: int = 0
    sql_errors: int = 0
    latencies: List[float] = field(default_factory=list)
    route_distribution: Dict[str, int] = field(default_factory=lambda: {"rag": 0, "sql": 0, "hybrid": 0})
    question_types: Dict[str, int] = field(default_factory=lambda: {"rag": 0, "sql": 0, "hybrid": 0})
    
    def record(
        self,
        route: str,
        format_valid: bool,
        had_repair: bool,
        had_sql_error: bool,
        latency: float,
        question_type: str = "unknown",
    ):
        """Record metrics for a single question."""
        self.total += 1
        self.route_distribution[route] = self.route_distribution.get(route, 0) + 1
        self.question_types[question_type] = self.question_types.get(question_type, 0) + 1
        
        if format_valid:
            self.format_valid += 1
            self.success += 1  # For now, success = valid format (could add answer correctness later)
        else:
            self.format_invalid += 1
        
        if had_repair:
            self.repairs_needed += 1
        if had_sql_error:
            self.sql_errors += 1
        
        self.latencies.append(latency)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        avg_latency = sum(self.latencies) / len(self.latencies) if self.latencies else 0.0
        success_rate = (self.success / self.total * 100) if self.total > 0 else 0.0
        format_accuracy = (self.format_valid / self.total * 100) if self.total > 0 else 0.0
        repair_rate = (self.repairs_needed / self.total * 100) if self.total > 0 else 0.0
        
        return {
            "total_questions": self.total,
            "success_rate": f"{success_rate:.1f}%",
            "format_accuracy": f"{format_accuracy:.1f}%",
            "avg_latency_seconds": f"{avg_latency:.2f}",
            "repair_rate": f"{repair_rate:.1f}%",
            "sql_error_rate": f"{(self.sql_errors / self.total * 100) if self.total > 0 else 0:.1f}%",
            "route_distribution": self.route_distribution,
            "question_type_distribution": self.question_types,
        }
    
    def print_summary(self):
        """Pretty print summary."""
        summary = self.get_summary()
        print("\n" + "="*60)
        print("EVALUATION METRICS SUMMARY")
        print("="*60)
        print(f"Total Questions: {summary['total_questions']}")
        print(f"Success Rate: {summary['success_rate']}")
        print(f"Format Accuracy: {summary['format_accuracy']}")
        print(f"Average Latency: {summary['avg_latency_seconds']}s")
        print(f"Repair Rate: {summary['repair_rate']}")
        print(f"SQL Error Rate: {summary['sql_error_rate']}")
        print(f"\nRoute Distribution:")
        for route, count in summary['route_distribution'].items():
            print(f"  {route}: {count}")
        print(f"\nQuestion Type Distribution:")
        for qtype, count in summary['question_type_distribution'].items():
            print(f"  {qtype}: {count}")
        print("="*60 + "\n")


