"""Paper scoring rules for one frozen request and completion."""
import json
from pathlib import Path
import re
import subprocess
import uuid
from .score_corrections import corrected_test, numeric_answer, plane179


def math_correct(question, completion):
    from .math_judge import MathJudge, last_boxed_only_string, normalize_final_answer, remove_boxed
    target = normalize_final_answer(remove_boxed(last_boxed_only_string(question["reference"]["solution"])))
    result = MathJudge().process_results({"answer": target}, [completion])["exact_match_flex"]
    if str(question["id"]) == "179":
        verdict, _ = plane179(completion, last_boxed_only_string, remove_boxed)
        if verdict is not None:
            result = verdict
    return bool(result)


def code_correct(question, completion, image):
    document, task = question["reference"], question["task"]
    code, test = completion, document["test"]
    if task == "humanevalplus":
        from .he_code import solution
        code = solution(completion, document)
        test += f"\ncheck({document['entry_point']})"
    payload = dict(code=code, test=corrected_test(task, str(question["id"]), test), task=task)
    name = "recurloop-grader-" + uuid.uuid4().hex
    payload["child"] = Path(__file__).with_name("code_child.py").read_text()
    supervisor = Path(__file__).with_name("sandbox.py").read_text()
    args = ["docker","run","--rm","--name",name,"--network","none","--read-only",
            "--user","65534:65534","--cap-drop","ALL","--security-opt","no-new-privileges",
            "--pids-limit","64","--memory","3g","--tmpfs","/tmp:rw,noexec,size=256m",
            "-e","OPENBLAS_NUM_THREADS=1","-i","--entrypoint","python",image,"-I","-B","-c",supervisor]
    try:
        proc = subprocess.run(args, input=json.dumps(payload), text=True, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker","rm","-f",name], capture_output=True)
        raise RuntimeError("Docker scorer exceeded its startup and execution allowance")
    if proc.returncode in (125,126,127):
        raise RuntimeError(f"Docker scorer could not run: {proc.stderr[-500:]}")
    if proc.returncode:
        return False
    record = json.loads(proc.stdout)
    if type(record.get("passed")) is not bool:
        raise ValueError("Missing sandbox verdict")
    return record["passed"]


def grade(question, row, image):
    task = question["task"]
    if "pairs" in question:
        return row["prediction"] == question["gold"]
    completion = row["completion"]
    if task in ("gsm8k","gsm_symbolic"):
        label = question["reference"]["short_answer"] if task == "gsm8k" else question["gold"]
        return numeric_answer(completion) == numeric_answer(str(label))
    if task == "bbh":
        hits = re.findall(r"(?<=the answer is )(.*)(?=.)", completion)
        return (hits[0].strip() if hits else "") == question["gold"]
    if task == "math500":
        return math_correct(question, completion)
    return code_correct(question, completion, image)

