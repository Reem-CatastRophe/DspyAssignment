"""Type parsing and validation utilities for answer formatting."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple


def parse_answer(answer: str, format_hint: str) -> Tuple[Any, bool, Optional[str]]:
    """
    Parse and validate answer against format_hint.
    
    Returns:
        (parsed_value, is_valid, error_message)
    """
    answer = answer.strip()
    
    # Remove markdown code blocks if present
    answer = re.sub(r'```(?:json|python)?\s*\n?(.*?)\n?```', r'\1', answer, flags=re.DOTALL)
    answer = answer.strip()
    
    try:
        if format_hint == "int":
            # Handle "14.0" -> 14, "14" -> 14
            try:
                parsed = int(float(answer))
                return parsed, True, None
            except (ValueError, TypeError):
                return None, False, f"Could not parse '{answer}' as int"
        
        elif format_hint == "float":
            try:
                parsed = float(answer)
                return round(parsed, 2), True, None
            except (ValueError, TypeError):
                return None, False, f"Could not parse '{answer}' as float"
        
        elif format_hint == "str":
            return answer, True, None
        
        elif format_hint.startswith("list[") and format_hint.endswith("]"):
            # Parse list format like "list[{product:str, revenue:float}]"
            try:
                # Try JSON first
                parsed = json.loads(answer)
                if not isinstance(parsed, list):
                    return None, False, f"Expected list, got {type(parsed).__name__}"
                return parsed, True, None
            except json.JSONDecodeError:
                # Try to extract from markdown or plain text
                # Look for array-like patterns
                match = re.search(r'\[(.*?)\]', answer, re.DOTALL)
                if match:
                    try:
                        parsed = json.loads('[' + match.group(1) + ']')
                        return parsed, True, None
                    except:
                        pass
                return None, False, f"Could not parse '{answer}' as list"
        
        elif format_hint.startswith("{") and format_hint.endswith("}"):
            # Parse dict format like "{category:str, quantity:int}"
            try:
                # Try JSON first
                parsed = json.loads(answer)
                if not isinstance(parsed, dict):
                    return None, False, f"Expected dict, got {type(parsed).__name__}"
                return parsed, True, None
            except json.JSONDecodeError:
                # Try to extract dict from text
                match = re.search(r'\{[^}]+\}', answer)
                if match:
                    try:
                        parsed = json.loads(match.group(0))
                        return parsed, True, None
                    except:
                        pass
                return None, False, f"Could not parse '{answer}' as dict"
        
        else:
            # Unknown format, return as-is but mark as potentially invalid
            return answer, False, f"Unknown format_hint: {format_hint}"
    
    except Exception as e:
        return None, False, f"Parse error: {str(e)}"


def format_answer_for_display(parsed: Any, format_hint: str) -> str:
    """Format parsed answer for nice display."""
    if format_hint in {"int", "float", "str"}:
        return str(parsed)
    elif format_hint.startswith("list[") or format_hint.startswith("{"):
        return json.dumps(parsed, indent=2)
    return str(parsed)


