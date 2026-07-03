#!/usr/bin/env python
r"""Run SDXL + Surreal Harmony LoRA locally and display every diffusion step live.

Requirements:
    C:\Users\User\anaconda3\python.exe -m pip install diffusers matplotlib

Usage:
    python surreal_harmony_live.py --prompt "a cathedral of glass dissolving into fractal neon forests"
    python surreal_harmony_live.py --prompt "..." --steps 30 --lora_strength 1.0
    python surreal_harmony_live.py --prompt "..." --preview_interval 2
"""

import argparse
import queue
import random
import sys
import threading
import time
from pathlib import Path

import torch
import numpy as np

# SDXL latent -> RGB approximation (same coefficients ComfyUI uses for fast previews).
# Used as a fallback when TAESD can't be loaded (e.g. offline).
_SDXL_LATENT_RGB = torch.tensor(
    [
        [0.3651, 0.4232, 0.4341],
        [-0.2533, -0.0042, 0.1068],
        [0.1076, 0.1111, -0.0362],
        [-0.3165, -0.2492, -0.2188],
    ]
)


def approx_latent_to_rgb(latents):
    """Fast low-res latent -> RGB via linear approximation (fallback preview)."""
    with torch.no_grad():
        latent = latents[0].float().cpu()  # (4, H, W)
        factors = _SDXL_LATENT_RGB.to(latent.dtype)
        rgb = torch.einsum("chw,cr->hwr", latent, factors)
        rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)
    return rgb.numpy()


def taesd_latent_to_rgb(taesd, latents):
    """High-res full-resolution preview via the TAESD tiny autoencoder."""
    with torch.no_grad():
        decoded = taesd.decode(latents.to(taesd.dtype)).sample[0].float().cpu()
        # TAESD may output [-1,1] or [0,1]; auto-detect and normalize to [0,1]
        if decoded.min() < -0.05:
            decoded = decoded * 0.5 + 0.5
        decoded = decoded.clamp(0.0, 1.0)
    return decoded.permute(1, 2, 0).numpy()


# ControlNet Union control_mode indices for xinsir/controlnet-union-sdxl-1.0.
# Each entry: (union_mode_index, detector_key) used to build the control map.
CONTROL_MODES = {
    "pose": (0, "openpose"),
    "depth": (1, "midas"),
    "scribble": (2, "pidinet"),
    "canny": (3, "canny"),
    "normal": (4, "normalbae"),
    "seg": (5, "passthrough"),  # supply an already-segmented map
}


class ControlPreprocessor:
    """Turns an input image into a ControlNet control map for the chosen mode.

    The detector model is loaded once and reused, which is essential for the
    webcam loop where a new frame is processed every few seconds.
    """

    def __init__(self, mode):
        self.mode = mode
        self.union_idx, self.key = CONTROL_MODES[mode]
        self.detector = self._load_detector(self.key)

    @staticmethod
    def _load_detector(key):
        if key == "canny":
            from controlnet_aux import CannyDetector
            return CannyDetector()
        if key == "midas":
            from controlnet_aux import MidasDetector
            return MidasDetector.from_pretrained("lllyasviel/Annotators")
        if key == "openpose":
            from controlnet_aux import OpenposeDetector
            return OpenposeDetector.from_pretrained("lllyasviel/Annotators")
        if key == "pidinet":
            from controlnet_aux import PidiNetDetector
            return PidiNetDetector.from_pretrained("lllyasviel/Annotators")
        if key == "normalbae":
            from controlnet_aux import NormalBaeDetector
            return NormalBaeDetector.from_pretrained("lllyasviel/Annotators")
        return None  # passthrough (e.g. seg)

    def __call__(self, image, width, height):
        src = image.convert("RGB").resize((width, height))
        if self.key == "canny":
            ctrl = self.detector(src, low_threshold=100, high_threshold=200)
        elif self.key == "pidinet":
            ctrl = self.detector(src, safe=True)
        elif self.detector is not None:
            ctrl = self.detector(src)
        else:
            ctrl = src
        return ctrl.convert("RGB").resize((width, height)), self.union_idx


def build_control_image(mode, image_path, width, height):
    """Single-image convenience wrapper around ControlPreprocessor."""
    from PIL import Image
    return ControlPreprocessor(mode)(Image.open(image_path), width, height)


def load_controlnet(model_ref, dtype):
    """Load a ControlNet Union model from a single .safetensors file, a diffusers
    directory, or a Hugging Face repo id.

    For local weights we prefer `from_single_file`, which infers the correct
    Union architecture from the checkpoint itself (a stock ControlNetModel
    config.json would otherwise mis-build the model)."""
    from diffusers import ControlNetUnionModel

    p = Path(model_ref)
    weights = None
    if p.is_file() and p.suffix == ".safetensors":
        weights = p
    elif p.is_dir():
        weights = next(p.glob("*.safetensors"), None)

    if weights is not None:
        print(f"[live] Loading ControlNet Union from single file: {weights.name}")
        try:
            return ControlNetUnionModel.from_single_file(str(weights), torch_dtype=dtype)
        except Exception as e:
            print(f"[live] from_single_file failed ({e}); trying from_pretrained...")
            return ControlNetUnionModel.from_pretrained(str(p if p.is_dir() else p.parent), torch_dtype=dtype)

    print(f"[live] Loading ControlNet Union: {model_ref}")
    return ControlNetUnionModel.from_pretrained(model_ref, torch_dtype=dtype)


def resolve_loras(args):
    """Return a list of (path, strength) tuples to apply, honoring --no_lora."""
    if args.no_lora or not args.lora:
        return []
    paths = list(args.lora)
    strengths = list(args.lora_strength)
    if len(strengths) == 1 and len(paths) > 1:
        strengths = strengths * len(paths)  # broadcast single strength to all
    if len(strengths) != len(paths):
        raise SystemExit(
            f"[live] ERROR: got {len(paths)} --lora paths but {len(strengths)} --lora_strength values"
        )
    return list(zip(paths, strengths))


def load_loras(pipe, loras):
    """Load and blend a list of (path, strength) LoRAs onto the pipeline.

    Returns a short human-readable label describing what was applied.
    """
    if not loras:
        print("[live] No LoRA — running plain base model.")
        return "base"

    names, weights, labels = [], [], []
    for i, (path, strength) in enumerate(loras):
        adapter = f"lora{i}"
        print(f"[live] Loading LoRA: {Path(path).name} @ {strength}")
        pipe.load_lora_weights(path, adapter_name=adapter)
        names.append(adapter)
        weights.append(strength)
        labels.append(f"{Path(path).stem}@{strength}")

    pipe.set_adapters(names, adapter_weights=weights)
    return " + ".join(labels)


def build_parser():
    p = argparse.ArgumentParser(description="Surreal Harmony SDXL live viewer")
    p.add_argument("--prompt", required=True, help="Positive prompt")
    p.add_argument("--negative", default="text, watermark, signature, low quality, blurry, photorealistic, 3d render", help="Negative prompt")
    p.add_argument("--base_model", default=r"C:\Users\User\ComfyUI-Shared\models\checkpoints\sd_xl_base_1.0.safetensors", help="SDXL base checkpoint path")
    p.add_argument("--lora", nargs="*", default=[r"C:\dev\ComfyUI\models\loras\Surreal Harmony.safetensors"],
                   help="One or more LoRA paths (space-separated). Pass none to run the base model.")
    p.add_argument("--lora_strength", nargs="*", type=float, default=[0.8],
                   help="Strength for each --lora (broadcast to all if a single value is given)")
    p.add_argument("--no_lora", action="store_true", help="Disable all LoRAs and run the plain base model")
    p.add_argument("--control_image", default=None,
                   help="Reference image to drive ControlNet. Enables ControlNet Union when set.")
    p.add_argument("--control_mode", choices=list(CONTROL_MODES.keys()), default="depth",
                   help="ControlNet modality (used only with --control_image)")
    p.add_argument("--controlnet_scale", type=float, default=0.35,
                   help="ControlNet conditioning scale (0=off, ~0.35 loose/dreamy, 1=strict)")
    p.add_argument("--controlnet_model", default=r"C:\Users\User\ComfyUI-Shared\models\controlnet",
                   help="ControlNet Union model: a diffusers dir, a .safetensors file, or an HF id")
    p.add_argument("--steps", type=int, default=20, help="Inference steps")
    p.add_argument("--cfg", type=float, default=8.0, help="Guidance scale")
    p.add_argument("--w", type=int, default=1024, help="Width")
    p.add_argument("--h", type=int, default=1024, help="Height")
    p.add_argument("--seed", type=int, default=None, help="Seed")
    p.add_argument("--output", default="output.png", help="Output base name")
    p.add_argument("--preview_interval", type=int, default=1, help="Decode latent every N steps (1 = every step)")
    p.add_argument("--preview", choices=["taesd", "approx"], default="taesd",
                   help="Preview mode: 'taesd' (high-res, downloads tiny VAE) or 'approx' (fast low-res, offline)")
    p.add_argument("--show", choices=["x0", "xt"], default="x0",
                   help="What to preview: 'x0' (predicted clean image, sharpens smoothly) or 'xt' (raw noisy latent)")
    p.add_argument("--fps", type=float, default=30.0,
                   help="Target display frames per second for interpolated playback")
    p.add_argument("--no_interpolate", action="store_true",
                   help="Disable cross-fade interpolation between diffusion steps")
    p.add_argument("--no_style", action="store_true", help="Don't append the dreamy style suffix")
    # Webcam mode: continuously grab frames and drive ControlNet from them.
    p.add_argument("--webcam", action="store_true",
                   help="Continuously capture the webcam and use each frame as the ControlNet input")
    p.add_argument("--webcam_index", type=int, default=0, help="OpenCV camera index")
    p.add_argument("--interval", type=float, default=5.0,
                   help="Seconds between webcam captures; generation is auto-tuned to fit this budget")
    p.add_argument("--min_steps", type=int, default=6, help="Lower bound for auto-tuned steps")
    p.add_argument("--max_steps", type=int, default=30, help="Upper bound for auto-tuned steps")
    p.add_argument("--blend", type=float, default=0.35,
                   help="Webcam-mode display blend: weight of the raw camera frame over the decoded latent preview (0=off, 1=camera only)")
    return p


# Resolution ladder (square) used when auto-tuning webcam generation to the budget.
RES_LADDER = [512, 640, 768, 896, 1024]


def tune_for_budget(ema_dt, budget, res, steps, args):
    """Given the measured seconds/step, pick (res, steps) for the next webcam
    generation so it finishes within `budget` seconds. Adjusts steps first, then
    steps the resolution up/down a rung when steps hit their bounds."""
    if not ema_dt or ema_dt <= 0:
        return res, steps

    target = int(budget / ema_dt)
    target = max(args.min_steps, min(args.max_steps, target))

    try:
        idx = RES_LADDER.index(res)
    except ValueError:
        idx = min(range(len(RES_LADDER)), key=lambda i: abs(RES_LADDER[i] - res))

    # Even at the fewest steps we blow the budget -> drop resolution a rung.
    if target <= args.min_steps and args.min_steps * ema_dt > budget and idx > 0:
        idx -= 1
        target = args.max_steps  # fresh budget at the smaller, faster resolution
    # Lots of headroom at max steps -> raise resolution a rung for more detail.
    elif target >= args.max_steps and args.max_steps * ema_dt < 0.6 * budget and idx < len(RES_LADDER) - 1:
        idx += 1

    return RES_LADDER[idx], target


def animate_generation(plt, pipe, fig, ax, im, args, *, prompt, generator,
                       width, height, steps, decode_preview, x0_holder,
                       use_controlnet, control_image, control_mode_idx,
                       status_prefix="", blend_image=None, blend_holder=None):
    """Run ONE generation in a worker thread and animate its steps onto
    (fig, ax, im) with timing + cross-fade interpolation.

    Returns (result_pil, ema_dt), or (None, None) if the window was closed."""
    q: "queue.Queue" = queue.Queue()
    x0_holder["latent"] = None  # reset per generation

    def worker():
        last_t = {"t": None}

        def callback_on_step_end(pipe_, step_index, timestep, callback_kwargs):
            now = time.perf_counter()
            dt = (now - last_t["t"]) if last_t["t"] is not None else None
            last_t["t"] = now
            if (step_index + 1) % args.preview_interval == 0:
                if args.show == "x0" and x0_holder["latent"] is not None:
                    preview_latent = x0_holder["latent"]
                else:
                    preview_latent = callback_kwargs["latents"]
                q.put(("frame", (step_index + 1, decode_preview(preview_latent), dt)))
            return callback_kwargs

        pipe_kwargs = dict(
            prompt=prompt,
            negative_prompt=args.negative,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=args.cfg,
            generator=generator,
            callback_on_step_end=callback_on_step_end,
            callback_on_step_end_tensor_inputs=["latents"],
        )
        if use_controlnet:
            pipe_kwargs["control_image"] = [control_image]
            pipe_kwargs["control_mode"] = [control_mode_idx]
            pipe_kwargs["controlnet_conditioning_scale"] = args.controlnet_scale

        try:
            image = pipe(**pipe_kwargs).images[0]
            q.put(("done", image))
        except Exception as e:
            q.put(("error", e))

    gen_thread = threading.Thread(target=worker, daemon=True)
    gen_thread.start()

    frame_dt = 1.0 / max(1.0, args.fps)
    ema_dt = None
    cur_img = None
    interp_from = None
    interp_to = None
    interp_start = 0.0
    cur_step = 0
    result = None

    while True:
        if not plt.fignum_exists(fig.number):  # user closed the window
            return None, None

        latest_frame = None
        try:
            while True:
                kind, payload = q.get_nowait()
                if kind == "frame":
                    latest_frame = payload
                elif kind == "done":
                    result = payload
                elif kind == "error":
                    raise payload
        except queue.Empty:
            pass

        if latest_frame is not None:
            cur_step, rgb, dt = latest_frame
            if dt is not None and dt > 0:
                ema_dt = dt if ema_dt is None else 0.6 * ema_dt + 0.4 * dt
            if args.no_interpolate or cur_img is None or cur_img.shape != rgb.shape:
                cur_img = rgb
                interp_from = interp_to = rgb
            else:
                interp_from = cur_img
                interp_to = rgb
                interp_start = time.perf_counter()

        if interp_to is not None:
            if args.no_interpolate or interp_from is interp_to:
                cur_img = interp_to
            else:
                dur = ema_dt if ema_dt else frame_dt
                alpha = min(1.0, (time.perf_counter() - interp_start) / max(dur, 1e-3))
                cur_img = (1.0 - alpha) * interp_from + alpha * interp_to
            shown = cur_img
            # Fade the camera out as denoising progresses: full blend at the first
            # step, none by the last, so the generation "emerges" from the frame.
            progress = min(1.0, cur_step / max(1, steps))
            blend_alpha = (blend_holder["v"] if blend_holder else 0.0) * (1.0 - progress)
            if blend_image is not None and blend_alpha > 0:
                if blend_image.shape != cur_img.shape:
                    # Match the preview resolution once (e.g. low-res approx previews).
                    from PIL import Image
                    resized = Image.fromarray((blend_image * 255).astype(np.uint8)).resize(
                        (cur_img.shape[1], cur_img.shape[0])
                    )
                    blend_image = np.asarray(resized, dtype=np.float32) / 255.0
                shown = blend_alpha * blend_image + (1.0 - blend_alpha) * cur_img
            im.set_data(shown)
            sps = f"{ema_dt * 1000:.0f} ms/step" if ema_dt else "estimating..."
            eta = f", ETA {ema_dt * (steps - cur_step):.1f}s" if ema_dt else ""
            ax.set_title(f"{status_prefix}Step {cur_step}/{steps}  ({sps}{eta})")

        if result is not None:
            break

        plt.pause(frame_dt)
        if not gen_thread.is_alive() and q.empty() and result is None:
            break

    return result, ema_dt


def main():
    try:
        import matplotlib.pyplot as plt
        from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
    except ImportError as e:
        print(f"[live] Missing dependency: {e}")
        print("[live] Run: C:\\Users\\User\\anaconda3\\python.exe -m pip install diffusers matplotlib")
        sys.exit(1)

    args = build_parser().parse_args()

    if not Path(args.base_model).exists():
        print(f"[live] ERROR: base model not found: {args.base_model}")
        sys.exit(1)

    loras = resolve_loras(args)
    for path, _ in loras:
        if not Path(path).exists():
            print(f"[live] ERROR: LoRA not found: {path}")
            sys.exit(1)

    # Webcam mode always drives ControlNet from the live frames.
    use_controlnet = (args.control_image is not None) or args.webcam
    if args.control_image is not None and not Path(args.control_image).exists():
        print(f"[live] ERROR: control image not found: {args.control_image}")
        sys.exit(1)

    seed = args.seed if args.seed is not None else random.randint(0, 2**32 - 1)
    print(f"[live] Seed: {seed}")
    generator = torch.Generator("cuda").manual_seed(seed)

    print("[live] Loading SDXL base model...")
    pipe = StableDiffusionXLPipeline.from_single_file(
        args.base_model,
        torch_dtype=torch.float16,
        variant="fp16",
    ).to("cuda")

    # Build the ControlNet Union pipeline once (the control map is supplied per run).
    preprocessor = None
    if use_controlnet:
        from diffusers import StableDiffusionXLControlNetUnionPipeline
        print(f"[live] Preparing ControlNet preprocessor ({args.control_mode})...")
        preprocessor = ControlPreprocessor(args.control_mode)
        controlnet = load_controlnet(args.controlnet_model, torch.float16)
        pipe = StableDiffusionXLControlNetUnionPipeline(
            vae=pipe.vae,
            text_encoder=pipe.text_encoder,
            text_encoder_2=pipe.text_encoder_2,
            tokenizer=pipe.tokenizer,
            tokenizer_2=pipe.tokenizer_2,
            unet=pipe.unet,
            controlnet=controlnet,
            scheduler=pipe.scheduler,
        ).to("cuda")

    lora_label = load_loras(pipe, loras)

    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)

    # Load TAESD for high-resolution previews (falls back to approx if unavailable)
    taesd = None
    preview_mode = args.preview
    if preview_mode == "taesd":
        try:
            from diffusers import AutoencoderTiny
            print("[live] Loading TAESD preview decoder (madebyollin/taesdxl)...")
            taesd = AutoencoderTiny.from_pretrained(
                "madebyollin/taesdxl", torch_dtype=torch.float16
            ).to("cuda")
        except Exception as e:
            print(f"[live] TAESD unavailable ({e}); falling back to fast approx preview.")
            preview_mode = "approx"

    def decode_preview(latents):
        if preview_mode == "taesd" and taesd is not None:
            return taesd_latent_to_rgb(taesd, latents)
        return approx_latent_to_rgb(latents)

    # To preview the predicted clean image (x0) rather than the noisy latent (xt),
    # wrap scheduler.step to capture `pred_original_sample` each step. This latent
    # lives in the same model space as `latents`, so the same decoders apply.
    x0_holder = {"latent": None}
    if args.show == "x0":
        _orig_step = pipe.scheduler.step

        def _step_capture(*step_args, **step_kwargs):
            out = _orig_step(*step_args, **step_kwargs)
            x0 = getattr(out, "pred_original_sample", None)
            if x0 is not None:
                x0_holder["latent"] = x0.detach()
            return out

        pipe.scheduler.step = _step_capture

    prompt = args.prompt if args.no_style else f"{args.prompt}, oldschool diffusion, surreal harmony, dreamlike, irrational, vivid colors, painterly"

    # Shared display window.
    print("[live] Starting live diffusion window...")
    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 10))
    im = ax.imshow(np.zeros((args.h, args.w, 3)), vmin=0, vmax=1)
    ax.axis("off")
    ax.set_title("Initializing...")

    # Live-adjustable webcam/latent blend (slider only shown in webcam mode).
    blend_holder = {"v": args.blend}
    if args.webcam:
        from matplotlib.widgets import Slider
        fig.subplots_adjust(bottom=0.09)
        slider_ax = fig.add_axes([0.3, 0.03, 0.45, 0.025])
        blend_slider = Slider(slider_ax, "Cam blend (start)", 0.0, 1.0, valinit=args.blend)
        blend_slider.on_changed(lambda v: blend_holder.__setitem__("v", float(v)))
    else:
        plt.tight_layout()
    fig.show()
    plt.pause(0.1)

    cn_label = f"  CN:{args.control_mode}@{args.controlnet_scale}" if use_controlnet else ""
    fig.canvas.manager.set_window_title(f"SDXL live — {lora_label}{cn_label}")

    out_dir = Path("output")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_base = Path(args.output)
    suffix = out_base.suffix or ".png"

    common = dict(
        prompt=prompt, generator=generator, decode_preview=decode_preview,
        x0_holder=x0_holder, use_controlnet=use_controlnet,
    )

    if args.webcam:
        run_webcam_loop(plt, pipe, fig, ax, im, args, preprocessor, common, out_dir,
                        blend_holder)
    else:
        # Single generation (optionally with a static control image).
        control_image, control_mode_idx = None, None
        if use_controlnet:
            print(f"[live] Preprocessing control image ({args.control_mode})...")
            control_image, control_mode_idx = build_control_image(
                args.control_mode, args.control_image, args.w, args.h
            )
        print(f"[live] Generating ({preview_mode} preview, LoRA: {lora_label}{cn_label})...")
        result, _ = animate_generation(
            plt, pipe, fig, ax, im, args,
            width=args.w, height=args.h, steps=args.steps,
            control_image=control_image, control_mode_idx=control_mode_idx,
            **common,
        )
        if result is not None:
            out_path = out_dir / f"{out_base.stem}_{seed}_{int(time.time())}{suffix}"
            result.save(out_path)
            print(f"[live] Saved → {out_path.resolve()}")
            ax.set_title("Final")
            im.set_data(np.array(result) / 255.0)
            plt.pause(0.1)

    print("[live] Close the window to exit.")
    plt.ioff()
    plt.show(block=True)


def run_webcam_loop(plt, pipe, fig, ax, im, args, preprocessor, common, out_dir,
                    blend_holder):
    """Continuously grab webcam frames, drive ControlNet from each, and auto-tune
    resolution/steps so every generation fits within --interval seconds."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(args.webcam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"[live] ERROR: could not open webcam index {args.webcam_index}")
        return

    # Leave margin in the budget for capture + control preprocessing + final decode.
    budget = max(1.0, args.interval - 1.2)
    res = min(args.w, 768)
    if res not in RES_LADDER:
        res = min(RES_LADDER, key=lambda r: abs(r - res))
    steps = min(args.steps, args.max_steps)

    print(f"[live] Webcam mode: capturing every {args.interval}s (budget {budget:.1f}s/gen). "
          f"Close the window to stop.")
    try:
        while plt.fignum_exists(fig.number):
            cycle_start = time.perf_counter()

            ok, frame = cap.read()
            if not ok:
                print("[live] WARN: failed to read webcam frame; retrying...")
                plt.pause(0.2)
                continue

            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            control_image, control_mode_idx = preprocessor(pil, res, res)
            # Raw camera frame (float 0-1) blended over the decoded latent preview.
            cam_np = np.asarray(pil.resize((res, res)), dtype=np.float32) / 255.0

            s = args.seed if args.seed is not None else random.randint(0, 2**32 - 1)
            common["generator"].manual_seed(s)

            status = f"cam {res}px {steps}st  "
            result, ema_dt = animate_generation(
                plt, pipe, fig, ax, im, args,
                width=res, height=res, steps=steps,
                control_image=control_image, control_mode_idx=control_mode_idx,
                status_prefix=status, blend_image=cam_np, blend_holder=blend_holder,
                **{k: v for k, v in common.items() if k != "generator"},
                generator=common["generator"],
            )
            if result is None:  # window closed mid-generation
                break

            out_path = out_dir / f"cam_{s}_{int(time.time())}.png"
            result.save(out_path)
            # Blend has fully faded by the final step; hold the pure generation.
            im.set_data(np.asarray(result, dtype=np.float32) / 255.0)

            # Auto-tune resolution/steps for the next capture from the measured speed.
            new_res, new_steps = tune_for_budget(ema_dt, budget, res, steps, args)
            if (new_res, new_steps) != (res, steps):
                print(f"[live] Auto-tune: {res}px/{steps}st -> {new_res}px/{new_steps}st "
                      f"({ema_dt * 1000:.0f} ms/step)")
            res, steps = new_res, new_steps

            # Hold the result until the capture interval elapses (keeping GUI alive).
            while plt.fignum_exists(fig.number) and (time.perf_counter() - cycle_start) < args.interval:
                plt.pause(0.05)
    finally:
        cap.release()
        print("[live] Webcam released.")


if __name__ == "__main__":
    main()
