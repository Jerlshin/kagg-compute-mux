def describe() -> dict:
    import os, platform, sys
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "cwd": os.getcwd(), "src": os.environ.get("KGX_SRC_DIR"), "out": os.environ.get("KGX_OUTPUT_DIR")}
