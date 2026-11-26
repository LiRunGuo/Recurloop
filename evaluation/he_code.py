"""Extract a single HumanEval+ solution without using test outcomes."""

import ast
import hashlib
import json

from evalplus.sanitize import sanitize


def has_body(code, entry_point):
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point:
            docstring = ast.get_docstring(node, clean=False)
            return len(node.body) > (docstring is not None)
    return False


def solution(completion, document):
    entry = document["entry_point"]
    full_function = sanitize(completion, entrypoint=entry)
    if has_body(full_function, entry):
        return full_function
    continuation = document["prompt"].rstrip() + "\n" + completion.lstrip("\r\n")
    return sanitize(continuation, entrypoint=entry)


def code_case(row, document, scorer):
    case = scorer.code_case(row, document)
    case["code"] = solution(row["completion"], document)
    del case["sha256"]
    case["sha256"] = hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()
    return case


if __name__ == "__main__":
    doc = {"entry_point": "identity", "prompt": 'def identity(x):\n    """Return x."""'}
    for reply in ("\n    return x\n", "```python\ndef identity(x):\n    return x\n```"):
        assert has_body(solution(reply, doc), doc["entry_point"])
    assert not has_body(solution("", doc), doc["entry_point"])
    print("PASS_HUMANEVAL_RESPONSE_EXTRACTION_CANARIES")
