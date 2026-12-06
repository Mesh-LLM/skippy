#!/usr/bin/env python3
"""Run the BFCL v4 multi-turn base cases against Inkling in local simulation."""
import argparse
import ast
from copy import deepcopy
from functools import cache
import importlib
import json
from pathlib import Path
import re
import subprocess
import sys

from bfcl_eval.constants.default_prompts import MAXIMUM_STEP_LIMIT
from bfcl_eval.constants.executable_backend_config import (
    CLASS_FILE_PATH_MAPPING,
    MULTI_TURN_FUNC_DOC_FILE_MAPPING,
    STATELESS_CLASSES,
)
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_checker as checker

CLASSES = {
    "GorillaFileSystem", "MathAPI", "MessageAPI", "TwitterAPI",
    "TicketAPI", "TradingBot", "TravelAPI", "VehicleControlAPI",
}
NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
CALL = "<|content_invoke_tool_json|>"
TEXT = "<|content_text|>"
ASSISTANT = "<|message_model|>"
END = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"
MAX_TOKENS = 1024


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def read_jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def schema(value):
    if isinstance(value, list):
        return [schema(item) for item in value]
    if not isinstance(value, dict):
        return value
    return {
        key: GORILLA_TO_OPENAPI.get(item, item) if key == "type" and isinstance(item, str) else schema(item)
        for key, item in value.items()
    }


@cache
def tool_schema(class_name, docs):
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": schema(tool["parameters"]),
            "type": "function",
        }
        for tool in read_jsonl(docs / MULTI_TURN_FUNC_DOC_FILE_MAPPING[class_name])
    ]


class Simulator:
    def __init__(self, docs):
        self.docs = docs
        self.instances = {}

    def tools(self, classes):
        if not set(classes) <= CLASSES:
            raise ValueError("only the offline BFCL base simulators are supported")
        return [tool for class_name in classes for tool in tool_schema(class_name, self.docs)]

    def execute(self, func_call_list, initial_config, involved_classes, model_name, test_entry_id,
                long_context=False, is_evaL_run=False):
        key = (model_name, test_entry_id, is_evaL_run)
        if key not in self.instances:
            self.instances[key] = {}
            for class_name in involved_classes:
                cls = getattr(importlib.import_module(CLASS_FILE_PATH_MAPPING[class_name]), class_name)
                instance = cls()
                if class_name not in STATELESS_CLASSES:
                    instance._load_scenario(deepcopy(initial_config.get(class_name, {})), long_context=long_context)
                self.instances[key][class_name] = instance

        instances = self.instances[key]
        methods = {
            tool["name"]: getattr(instances[class_name], tool["name"])
            for class_name in involved_classes for tool in tool_schema(class_name, self.docs)
        }
        responses = []
        for call in func_call_list:
            node = ast.parse(call, mode="eval").body
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                raise ValueError("invalid simulated function call")
            if node.func.id not in methods or any(item.arg is None for item in node.keywords):
                raise ValueError("function must be declared in the benchmark")
            args = [ast.literal_eval(arg) for arg in node.args]
            kwargs = {item.arg: ast.literal_eval(item.value) for item in node.keywords}
            try:
                result = methods[node.func.id](*args, **kwargs)
                responses.append(json.dumps(result) if isinstance(result, dict) else str(result))
            except Exception as error:
                responses.append(f"Error during execution: {error}")
        return responses, instances


def parser_call(raw, allowed):
    if CALL not in raw:
        return None
    name, payload = raw.split(CALL, 1)
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError("malformed invocation")
    callee = value.get("name")
    if not isinstance(callee, str) or not NAME.fullmatch(callee) or callee not in allowed:
        raise ValueError("unknown simulated function")
    if name.strip() and name.strip() != callee:
        raise ValueError("tool name disagrees with invocation payload")
    arguments = value.get("args", value.get("arguments"))
    if not isinstance(arguments, dict):
        raise ValueError("malformed invocation arguments")
    canonical(arguments)
    if any(not NAME.fullmatch(key) for key in arguments):
        raise ValueError("invalid argument name")
    return callee, callee + "(" + ", ".join(f"{key}={arg!r}" for key, arg in arguments.items()) + ")"


def parse_turn(raw, allowed):
    return [
        call for block in raw.split(END)
        if (call := parser_call(block.removeprefix(ASSISTANT), allowed)) is not None
    ]


def verify_tool_stream(generate, label):
    specs = [{
        "name": "get_temperature",
        "description": "Return the ambient temperature for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        "type": "function",
    }]
    prompt = (
        "<|message_system|>tool_declare<|content_xml|>" + canonical(specs) + END
        + "<|message_system|><|content_text|>Thinking effort level: 0" + END
        + "<|message_user|><|content_text|>Call get_temperature with city Paris. Use the tool before answering."
        + END + ASSISTANT
    )
    raw, tokens, reason = generate(prompt)
    calls = parse_turn(raw, {"get_temperature"})
    found = calls == [("get_temperature", "get_temperature(city='Paris')")]
    print("GOAL_BFCL_POSITIVE_CONTROL", label, reason, tokens, found, flush=True)
    if reason != "eos" or not found:
        raise RuntimeError("model did not complete the positive tool-call control")


def evaluate(row, truth, generate, simulator, label):
    entry_id = row["id"]
    prefix = "<|message_system|>tool_declare<|content_xml|>" + canonical(simulator.tools(row["involved_classes"])) + END
    prefix += "<|message_system|><|content_text|>Thinking effort level: 0" + END
    allowed = {tool["name"] for tool in simulator.tools(row["involved_classes"])}
    turns = []
    total_tokens = 0
    malformed = 0
    forced = False
    for turn in row["question"]:
        for message in turn:
            if message["role"] != "user":
                raise ValueError("expected the users from the BFCL base dataset")
            prefix += "<|message_user|>" + TEXT + message["content"] + END
        calls = []
        for _ in range(MAXIMUM_STEP_LIMIT + 1):
            raw, tokens, reason = generate(prefix + ASSISTANT)
            total_tokens += tokens
            if reason != "eos":
                forced = True
                break
            try:
                parsed = parse_turn(raw, allowed)
            except (ValueError, TypeError, SyntaxError):
                malformed += 1
                parsed = []
            prefix += ASSISTANT + raw + ("" if raw.endswith(END) else END) + END_SAMPLING
            if not parsed:
                break
            expressions = [expression for _, expression in parsed]
            calls.append(expressions)
            responses, _ = simulator.execute(
                expressions, row["initial_config"], row["involved_classes"], label, entry_id,
            )
            for (name, _), response in zip(parsed, responses):
                prefix += "<|message_tool|>" + name + TEXT + response + END
        else:
            forced = True
        turns.append(calls)
        if forced:
            break

    if forced:
        result = {"valid": False, "error_type": "generation_bound"}
    else:
        result = checker.multi_turn_checker(turns, truth, row, "multi_turn_base", label)
    return {
        "id": entry_id,
        "arm": label,
        "valid": result["valid"],
        "error_type": result.get("error_type"),
        "generated_tokens": total_tokens,
        "invocations": sum(len(turn) for turn in turns),
        "malformed": malformed,
    }


def native_arms(workspace):
    import mlx.core as mx
    from mlx_vlm import load

    sys.path.insert(0, str(Path(__file__).parent))
    from humaneval import load_fitted_switch

    mx.random.seed(42)
    mx.set_default_device(mx.gpu)
    mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.set_default_device(mx.cpu)
    model, processor = load(str(workspace / "reference-weights"), trust_remote_code=False, strict=True)
    mx.set_default_device(mx.gpu)
    tok = processor.tokenizer
    switch = model.language_model.model.layers[6].mlp.switch_mlp
    fitted = load_fitted_switch(workspace, workspace / "fitted/g64")
    native = {name: getattr(switch, name) for name in fitted}
    stop = tok.convert_tokens_to_ids(END_SAMPLING)

    def select(label):
        for name, module in (native if label == "native" else fitted).items():
            setattr(switch, name, module)
        state = model.make_cache()
        processed = []

        def generate(prompt):
            nonlocal state, processed
            ids = tok.encode(prompt, add_special_tokens=False)
            if len(ids) + MAX_TOKENS > 12288:
                return "", 0, "context"
            if len(ids) <= len(processed) or ids[:len(processed)] != processed:
                state = model.make_cache()
                processed = []
            for start in range(len(processed), len(ids), 512):
                logits = model.language_model(mx.array([ids[start:start + 512]]), cache=state).logits[0, -1, :]
                mx.eval(logits)
            processed = list(ids)
            generated = []
            reason = "limit"
            for _ in range(MAX_TOKENS):
                token = int(mx.argmax(logits).item())
                if token == stop:
                    reason = "eos"
                    break
                generated.append(token)
                logits = model.language_model(mx.array([[token]]), cache=state).logits[0, -1, :]
                mx.eval(logits)
                processed.append(token)
            return tok.decode(generated, skip_special_tokens=False), len(generated), reason

        return generate
    return select


def gguf_arm(runner):
    def generate(prompt):
        runner.stdin.write(f"text {MAX_TOKENS} {prompt.encode().hex()}\n")
        runner.stdin.flush()
        result = json.loads(runner.stdout.readline())
        raw = bytes.fromhex(result["completion_hex"]).decode("utf-8", errors="replace")
        return raw, result["n_generated"], result["reason"]
    return generate


def previous_outcomes(path, cases, arms):
    if path is None:
        return {}
    ids = {row["id"] for row in cases}
    outcomes = {}
    for row in read_jsonl(path):
        key = (row["id"], row["arm"])
        if key in outcomes or key[0] not in ids or key[1] not in arms:
            raise ValueError(f"unexpected or duplicate BFCL outcome {key}")
        if type(row.get("valid")) is not bool:
            raise ValueError(f"invalid BFCL verdict for {key}")
        outcomes[key] = row
    return outcomes


def run(cases, truth, simulator, output, arms, resume_outcomes=None):
    previous = previous_outcomes(resume_outcomes, cases, arms)
    if previous:
        print("GOAL_BFCL_RESTORED", len(previous), "case-arm outcomes", flush=True)
    with output.open("x") as stream:
        for index, row in enumerate(cases):
            labels = list(arms)
            if index % 2:
                labels.reverse()
            for label in labels:
                outcome = previous.get((row["id"], label))
                if outcome is None:
                    outcome = evaluate(row, truth[row["id"]], arms[label](), simulator, label)
                print(json.dumps(outcome), file=stream, flush=True)
            if (index + 1) % 10 == 0 or index + 1 == len(cases):
                print("GOAL_BFCL_PROGRESS", index + 1, len(cases), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--resume-outcomes", type=Path, help="reuse scored rows from an earlier identical run")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-check", action="store_true")
    group.add_argument("--workspace", type=Path)
    group.add_argument("--gguf", nargs=2, metavar=("RUNNER", "MODEL"))
    parser.add_argument("--gguf-arm", choices=("gsq-rco-iq3-s", "gsq-rco-iq3-s-m1", "iq3-s-layer6-g64"))
    args = parser.parse_args()
    if args.self_check and args.resume_outcomes is not None:
        parser.error("--resume-outcomes is for model runs")
    if args.gguf_arm and not args.gguf:
        parser.error("--gguf-arm requires --gguf")
    if not args.self_check and args.output is None:
        parser.error("model runs require an output path")
    cases = read_jsonl(args.data / "BFCL_v4_multi_turn_base.json")
    truth = {row["id"]: row["ground_truth"] for row in read_jsonl(args.data / "possible_answer" / "BFCL_v4_multi_turn_base.json")}
    if len(cases) != 200 or len(truth) != 200 or {row["id"] for row in cases} != set(truth):
        raise ValueError("expected all 200 paired BFCL base cases")
    simulator = Simulator(args.data / "multi_turn_func_doc")
    checker.execute_multi_turn_func_call = simulator.execute
    if args.self_check:
        for row in cases:
            calls = truth[row["id"]]
            if len(row["question"]) != len(calls):
                raise ValueError("turns do not match")
            result = checker.multi_turn_checker([[turn] for turn in calls], calls, row, "multi_turn_base", "aa")
            if not result["valid"]:
                raise RuntimeError(f"BFCL A/A failed for {row['id']}: {result.get('error_type')}")
        print("BFCL A/A matched 200/200", flush=True)
    elif args.workspace:
        select = native_arms(args.workspace)
        arms = {"native": lambda: select("native"), "g64-core": lambda: select("g64-core")}
        for label, new_session in arms.items():
            verify_tool_stream(new_session(), label)
        run(cases, truth, simulator, args.output, arms, args.resume_outcomes)
    else:
        label = args.gguf_arm or "gsq-rco-iq3-s"
        with subprocess.Popen(args.gguf, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as runner:
            verify_tool_stream(gguf_arm(runner), label)
            run(cases, truth, simulator, args.output, {label: lambda: gguf_arm(runner)}, args.resume_outcomes)
            runner.stdin.close()
            if runner.wait() != 0:
                raise RuntimeError("GGUF runner failed")


if __name__ == "__main__":
    main()
