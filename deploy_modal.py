"""Host demo/app.py on Modal: `modal deploy deploy_modal.py`."""
from pathlib import Path

import modal

HERE = Path(__file__).parent
image = modal.Image.debian_slim(python_version="3.11").pip_install_from_requirements(
    str(HERE / "requirements.txt"), extra_index_url="https://download.pytorch.org/whl/cpu")
for d, skip in (("code", []), ("demo", ["runs"]), ("outputs", ["*.npz"]), ("samples", [])):
    image = image.add_local_dir(HERE / d, f"/root/app/{d}", ignore=skip + ["__pycache__"])

app = modal.App("oct-freq-denoising", image=image)


# Gradio keeps per-session state in memory, so a single container serves every visitor.
@app.function(cpu=2, memory=2048, max_containers=1, scaledown_window=600, timeout=600)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    import sys

    import gradio as gr
    from fastapi import FastAPI

    sys.path.insert(0, "/root/app/demo")
    import app as demo

    return gr.mount_gradio_app(FastAPI(), demo.app.queue(), path="/")
