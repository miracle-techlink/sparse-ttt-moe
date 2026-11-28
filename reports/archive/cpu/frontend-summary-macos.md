# TileLang 前端和 Metal 离线预检

- 环境：本机 macOS arm64，隔离安装在 `/tmp/ttt-tilelang-frontend` 的 TileLang 0.1.15；该目录不修改项目 Python 环境。
- [T.prim_func 前端解析](frontend-parse-macos.json)：36/36 builder 通过。
- [Metal 目标离线 lowering](frontend-metal-macos.json)：35/36 builder 通过；`matmul_kernel._build_kernel` 报 Metal `Expected 2D destination for simdgroup store`。
- macOS Metal wheel 没有 CUDA lowering 所需 FFI，无法在本机执行 CUDA lowering 或编译。这些检查没有执行任何 kernel、数值测试或 profiling；Metal 失败不证明 CUDA 一定失败或成功。

可在项目根目录运行：

```bash
PYTHONPATH=/tmp/ttt-tilelang-frontend \
  /Users/daniel/Documents/Codex/2026-11-26/https-mp-csdn-net-mp-blog/work/moe_env/bin/python \
  benchmarks/check_tilelang_frontend.py --target parse

PYTHONPATH=/tmp/ttt-tilelang-frontend \
  /Users/daniel/Documents/Codex/2026-11-26/https-mp-csdn-net-mp-blog/work/moe_env/bin/python \
  benchmarks/check_tilelang_frontend.py --target metal
```

`--target metal` 因上述失败返回非零，不会报告为通过。这是一次性临时环境；后续仍需在 A100 运行实际 CUDA 编译和数值验证。
