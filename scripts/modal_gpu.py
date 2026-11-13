"""Deploy with: modal deploy scripts/modal_gpu.py"""

from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("fremover-gpu")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.11.0", "torchvision==0.26.0",
                 index_url="https://download.pytorch.org/whl/cu130")
    .pip_install(
        "numpy==2.5.2", "opencv-python-headless==5.0.0.93", "av==19.0.2",
        "pillow==12.3.0", "scipy==1.18.1", "einops==0.8.2", "tqdm==4.70.1",
        "diffusers==0.41.0", "transformers==5.20.2", "accelerate==1.15.0",
        "huggingface_hub==1.33.0", "safetensors==0.8.0",
    )
    .add_local_file(ROOT / "scripts/setup_models.py", "/opt/fremover/scripts/setup_models.py", copy=True)
    .run_commands("python /opt/fremover/scripts/setup_models.py propainter minimax lama sam2 florence")
    .env({"WMC_HOME": "/opt/fremover", "PYTHONPATH": "/opt/fremover/src"})
    .add_local_dir(ROOT / "src/watermark_cleaner", "/opt/fremover/src/watermark_cleaner",
                   ignore=["**/__pycache__/**", "**/*.pyc"])
)


@app.cls(image=image, gpu=["L4", "A10"], min_containers=0, max_containers=1,
         scaledown_window=15, timeout=300, cpu=1, memory=4096)
class GpuWorker:
    @modal.enter()
    def initialize(self):
        self.engine = None
        self.engine_key = None

    def release_engine(self):
        if self.engine is not None:
            self.engine.unload()
            self.engine = self.engine_key = None

    @modal.method()
    def inpaint(self, model, options, frames, masks):
        from watermark_cleaner.engines import create_engine
        from watermark_cleaner.still_detect import FlorenceDetector
        from watermark_cleaner.tracking import SamTracker

        if model not in {"propainter", "minimax", "lama"}:
            raise ValueError("Unknown GPU repair model")
        FlorenceDetector.release()
        SamTracker.release()
        key = (model, options)
        if self.engine_key != key:
            self.release_engine()
            self.engine = create_engine(model, **options)
            self.engine_key = key
        return self.engine.inpaint(frames, masks)

    @modal.method()
    def florence(self, frame, task, text):
        from watermark_cleaner.still_detect import FlorenceDetector

        self.release_engine()
        return FlorenceDetector.shared()._run(frame, task, text)

    @modal.method()
    def segment(self, frame, prompt):
        from watermark_cleaner.tracking import Prompt, SamTracker

        self.release_engine()
        return SamTracker.shared().segment(frame, Prompt(**prompt))

    @modal.method()
    def track_window(self, frames, prompt):
        import numpy as np
        from watermark_cleaner.tracking import Prompt, SamTracker

        self.release_engine()
        masks = []
        SamTracker.shared()._stream(frames, Prompt(**prompt), masks.append)
        return np.packbits(np.stack(masks) > 0, axis=-1)
