#!/usr/bin/env python3
"""Run the pinned EvalPlus image with its upstream task-32 oracle fix."""
import inspect
from importlib.metadata import version
import sys

import evalplus.eval as scoring
from evalplus.evaluate import evaluate

if version("evalplus") != "0.4.0.dev2":
    raise RuntimeError("expected the pinned EvalPlus image")

# evalplus/evalplus@6eb1e199c2e370518e7bf3e8eee6322c2b23c89c
# The released image omits the completion accounting for valid polynomial roots.
source = inspect.getsource(scoring.unsafe_execute)
line = "                            assert abs(_poly(*inp, out)) <= atol\n"
continued = "                            continue\n"
old = line + continued
fixed = line + "                            details[i] = True\n                            progress.value += 1\n" + continued
if source.count(old) != 1:
    raise RuntimeError("the pinned task-32 scorer branch did not match")
exec(compile(source.replace(old, fixed), scoring.__file__, "exec"), scoring.__dict__)

evaluate(dataset="humaneval", samples=sys.argv[1], parallel=4)
