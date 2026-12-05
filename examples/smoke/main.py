"""kgx smoke workload: CPU-only, a few seconds. Exercises bundling, imports, arguments and outputs."""
import argparse, json, os, pathlib

from helper import describe  # a sibling module: proves the bundle is importable

p = argparse.ArgumentParser()
p.add_argument("--steps", type=int, default=3)
a = p.parse_args()
info = describe()
info["steps"] = sum(range(a.steps))
info["inputs"] = sorted(os.listdir("/kaggle/input")) if os.path.isdir("/kaggle/input") else []
print("KGX-SMOKE", json.dumps(info))
pathlib.Path("relative_out").mkdir(exist_ok=True)
pathlib.Path("relative_out/result.json").write_text(json.dumps(info))              # copied back at the end
pathlib.Path(os.environ["KGX_OUTPUT_DIR"], "direct.txt").write_text("written directly\n")
