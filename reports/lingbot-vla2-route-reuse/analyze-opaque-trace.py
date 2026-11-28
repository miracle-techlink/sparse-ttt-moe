#!/usr/bin/env python3
"""Count actual custom-op invocations and their CUDA kernels in a Kineto trace."""
import collections
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).with_name("opaque-kernel-trace.json")
events = json.loads(path.read_text())["traceEvents"]
ops = [x for x in events if x.get("cat") == "cpu_op" and x.get("name") == "sparse_ttt::_token_routed_read"]
op_ids = [x["args"]["External id"] for x in ops]
ids = set(op_ids)
kernels = [x for x in events if x.get("cat") == "kernel" and x.get("args", {}).get("External id") in ids]
by_op = collections.Counter(x["args"]["External id"] for x in kernels)
main = [x for x in events if x.get("cat") == "kernel" and x.get("name") == "main_kernel"]
print("custom-op events / unique External IDs:", len(ops), len(ids))
print("kernels attached to custom ops:", len(kernels))
print("number of kernels per custom op:", dict(collections.Counter(by_op[i] for i in op_ids)))
print("kernel names:", dict(collections.Counter(x["name"] for x in kernels)))
print("main_kernel events outside these custom ops:", len(main) - sum(x["name"] == "main_kernel" for x in kernels))
print("unique kernel correlation IDs:", len({x["args"]["correlation"] for x in kernels}))
print("grid counts:", dict(collections.Counter(tuple(x["args"]["grid"]) for x in kernels)))
assert len(ops) == len(ids) == 90
assert len(kernels) == 270 and all(by_op[i] == 3 for i in op_ids)
assert all(x["name"] == "main_kernel" for x in kernels)
assert len(main) == 270 and len({x["args"]["correlation"] for x in kernels}) == 270
