# Mystery Shorts 3D

This repository turns 15 sequential portrait images into an original 30-second, 1080x1920 science short. It is built for an NVIDIA L4 and a tight runtime budget. It does **not** run a diffusion video model 15 times. Instead, Depth Anything estimates scene geometry once, the renderer creates depth-dependent camera motion, and NVENC encodes 900 frames. This makes every shot move in 3D while keeping the source images stable and the total GPU session practical.

The included episode is **The Cave That Shouldn't Exist**, about the Cave of Crystals beneath Naica, Mexico. The writing uses a fast hook, escalating explanation, a reveal, and an unresolved loop. It does not imitate any creator's exact wording, voice, or branding.

## What the pipeline produces

- Exact duration: 30.00 seconds
- Exact canvas: 1080x1920, 9:16 portrait
- Frame rate: 30 fps, 900 frames
- 15 depth-animated scenes, two seconds each
- Transitions choreographed inside the fixed timeline
- Scene-locked neural narration and original procedural sound design
- Burned-in high-contrast captions plus a separate SRT file
- H.264 NVENC video and AAC audio, normalized to -14 LUFS

## Step 1: Generate the 15 images

Open [PROMPTS.md](PROMPTS.md). Copy the continuity lock plus prompt 01 into Gemini, choose 9:16, and generate at the highest supported resolution. For each later scene, attach the previous scene as a reference before pasting the continuity lock and that scene's prompt.

Download the files with these exact names:

```text
assets/images/01.png
assets/images/02.png
...
assets/images/15.png
```

Use PNG where possible. JPG, JPEG, and WebP are also accepted if the two-digit basename is unchanged. The prompts intentionally match circles, diagonals, waterlines, and crystal edges between adjacent shots; do not casually reorder them.

## Step 2: Upload the project to Lightning AI

Create a Lightning Studio with an **L4 GPU**. Upload this entire repository, then upload the 15 images into `assets/images/`. Keep the GPU stopped while generating and organizing images. Start the L4 only immediately before setup/rendering.

The image prompts and editorial plan do not guarantee views. Retention also depends on the first-frame readability, factual credibility, voice delivery, title, thumbnail, and audience response. This pipeline optimizes the controllable production factors without claiming a view count.

## Step 3: Install and validate

Run the commands in [Lightning AI terminal commands](#lightning-ai-terminal-commands). Validation must show 15 portrait images and this line:

```text
Timeline: 1080x1920, 30 fps, 900 frames, 30.00 seconds
```

Fix any rejected image before rendering. An image below 1080x1920 is accepted but flagged `will upscale`; replacing it with a higher-resolution Gemini export is better.

## Step 4: Review the commentary

The exact voiceover is in `project.yaml`, one line per two-second shot. Edit `narration`, `caption`, or `highlight` there if needed, but keep lines short. The narrator fits each line into its own scene, so long prose will sound unnaturally fast.

The default voice is an original general-purpose English neural voice. Change `audio.voice` to another Edge TTS voice if desired. Do not clone or impersonate a real creator's voice.

Useful voice discovery command:

```bash
edge-tts --list-voices | grep 'en-US'
```

## Step 5: Render in budget

`shorts3d all` performs these operations in order:

1. Synthesize and time-fit 15 narration lines.
2. Generate a copyright-safe ambient bed, impacts, whooshes, and chimes.
3. Validate all input images.
4. Estimate and cache 15 depth maps on the L4.
5. Render depth parallax, camera paths, particles, captions, and transitions.
6. Encode with the L4's H.264 NVENC hardware encoder.
7. Mix and loudness-normalize the final audio.

The first run downloads the depth model. Depth maps remain in `cache/depth/`, so a later edit to captions or motion reuses them unless an image changes. Stop the GPU as soon as the final verification commands pass.

## Step 6: Inspect before publishing

Download and watch `output/cave_of_crystals_short.mp4` with sound. Check every cut for broken AI anatomy, warped text-like artifacts, unreadable captions, narration rushed beyond comprehension, or a transition that hides the scientific subject.

Recommended upload copy:

```text
Title: The Cave That Grew School-Bus-Sized Crystals
Description: Nearly 300 meters beneath Naica, Mexico, heat and mineral-rich water created some of the largest natural crystals ever found. #science #mystery #geology #shorts
```

Do not add unverified claims such as "scientists cannot explain it." The actual mechanism is more interesting and protects channel credibility.

## Commands for individual stages

```bash
shorts3d validate
shorts3d narrate
shorts3d sound
shorts3d render
shorts3d assemble
```

Use individual commands when revising. Editing only narration requires `narrate` then `assemble`. Editing captions or camera motion requires `render` then `assemble`. Replacing an image automatically invalidates only that image's depth cache.

## Lightning AI terminal commands

Run this complete block from the uploaded project directory:

```bash
# Confirm the L4 and enter the project.
nvidia-smi
cd /teamspace/studios/this_studio/del_anim

# Create an isolated environment while reusing Lightning's CUDA-enabled PyTorch.
python -m venv .venv --system-site-packages
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install -r requirements.txt

# Install FFmpeg only if `ffmpeg -version` fails.
ffmpeg -version || (sudo apt-get update && sudo apt-get install -y ffmpeg)

# Verify dependencies, CUDA, NVENC, input assets, and the exact timeline.
.venv/bin/shorts3d doctor
.venv/bin/python -m pytest -q

# Produce narration, sound design, depth maps, animation, captions, and final MP4.
.venv/bin/shorts3d all

# Verify the deliverable dimensions, duration, codecs, and frame rate.
ffprobe -v error -show_entries stream=codec_name,width,height,r_frame_rate -show_entries format=duration -of default=noprint_wrappers=1 output/cave_of_crystals_short.mp4
ls -lh output/cave_of_crystals_short.mp4 output/captions.srt
```

Expected probe values include `h264`, `1080`, `1920`, `30/1`, `aac`, and a duration extremely close to `30.000000`. Then download the MP4 and **stop the Lightning Studio/GPU immediately**.

If the uploaded folder has a different name, replace the `cd` path. To locate it:

```bash
find /teamspace/studios/this_studio -maxdepth 2 -name project.yaml -print
```

## Repair a NumPy binary incompatibility

If an earlier install reports `numpy.dtype size changed`, it upgraded the shared
Lightning environment to NumPy 2.x while scikit-learn still expected NumPy 1.x.
Pull this revision and rebuild the project-local environment:

```bash
cd ~/del_anim
git pull
rm -rf .venv
python -m venv .venv --system-site-packages
.venv/bin/python -m pip install --upgrade pip setuptools wheel
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/shorts3d doctor
```

The explicit `.venv/bin/...` paths prevent accidental installation into
`/home/zeus/miniconda3/envs/cloudspace`. If that base environment was already
modified and `doctor` still fails, repair its ABI once, then rebuild the venv:

```bash
/home/zeus/miniconda3/envs/cloudspace/bin/python -m pip install --force-reinstall --no-cache-dir "numpy==1.26.4"
rm -rf .venv
python -m venv .venv --system-site-packages
.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
.venv/bin/shorts3d doctor
.venv/bin/shorts3d render
.venv/bin/shorts3d assemble
```

## Troubleshooting

**`h264_nvenc` unavailable:** The renderer automatically falls back to CPU `libx264`, but that is slower. Confirm the Studio is actually attached to an NVIDIA L4 and that FFmpeg was built with NVENC.

**CUDA reports false:** Recreate the Studio with an L4 or install the matching CUDA PyTorch build from the official PyTorch selector. Do not guess a CUDA wheel version.

**Narration service is unreachable:** Run `shorts3d sound` and `shorts3d render`, record the 15 lines from `project.yaml` externally, place an exact 30-second mono/stereo WAV at `assets/audio/narration.wav`, then run `shorts3d assemble`.

**A camera move bends a face:** Reduce that scene's `motion.x`, `motion.y`, and `motion.zoom` in `project.yaml`, then rerun `shorts3d render` and `shorts3d assemble`.

**A prompt creates labels:** Regenerate it. AI-rendered text should never be used; captions are added by this repository.
"# del_anim" 
"# del_anim" 
