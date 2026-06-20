# Mystery Shorts 3D

This repository turns 15 sequential portrait keyframes into one continuous 30-second, 1080x1920 science animation. It uses the official **LTX-Video 2B endpoint-conditioning pipeline** on an NVIDIA L4. Every two-second bridge starts on image N and is forced to end on image N+1; the next bridge begins on those identical keyframe pixels. The last image bridges back to image 1, producing an uninterrupted loop without crossfades, wipes, flashes, or scene-transition effects.

The included episode is **The Cave That Shouldn't Exist**, about the Cave of Crystals beneath Naica, Mexico. The writing uses a fast hook, escalating explanation, a reveal, and an unresolved loop. It does not imitate any creator's exact wording, voice, or branding.

## What the pipeline produces

- Exact duration: 30.00 seconds
- Exact canvas: 1080x1920, 9:16 portrait
- Frame rate: 30 fps, 900 frames
- 15 endpoint-conditioned diffusion bridges, two seconds each
- Detailed per-bridge prompts for coherent camera and physical motion
- Pixel-locked shared keyframes and direct concatenation with no transition effects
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

The original photoreal keyframes used by the first render contain inconsistent human faces, changing crystal layouts, and abrupt lens/scale changes. Endpoint conditioning can make their boundaries continuous, but it cannot make baked-in artifacts look professionally modeled. For the cleaner educational 3D result, regenerate all 15 images with the revised continuity lock in `PROMPTS.md`, especially the opaque-visor researcher. Reusing the old images is supported but will preserve some of their synthetic appearance.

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
4. Generate and cache 15 start/end-conditioned LTX bridges on the L4.
5. Lock each bridge's first and last frames to the shared Gemini keyframes.
6. Resample the 57-frame bridges and directly concatenate them at 30 fps.
7. Encode with the L4's H.264 NVENC hardware encoder.
8. Mix and loudness-normalize the final audio.

The first run downloads LTX-Video 0.9.5 and is the expensive run. Individual bridges remain in `cache/diffusion_bridges/`; rerunning after a failure reuses every bridge whose two keyframes, prompt, and model settings are unchanged. `shorts3d resume` also reuses valid narration, ambience, and signed final-stage renders. Stop the GPU as soon as the final verification commands pass.

## Step 6: Inspect before publishing

Download and watch `output/cave_of_crystals_short.mp4` with sound. Check bridge interiors for geometry morphing, broken anatomy, camera jumps, unreadable captions, or rushed narration. Shared keyframe boundaries should have no visual cut.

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

Use individual commands when revising. Editing only narration requires `narrate` then `assemble`. Editing captions requires `render` then `assemble`. Replacing one image or changing its `diffusion` settings invalidates only that scene's diffusion clip. Use `resume` after an interrupted run.

## Lightning AI terminal commands

Run this complete block from the uploaded project directory:

```bash
# Confirm the L4, enter the project, then run the idempotent setup and renderer.
nvidia-smi
cd /teamspace/studios/this_studio/del_anim
bash scripts/lightning.sh --render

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

If an earlier install reports `numpy.dtype size changed`, it upgraded Lightning's
managed Conda environment to NumPy 2.x while scikit-learn still expected NumPy 1.x.
Lightning Studios block additional venvs. Pull this revision and let the setup script
repair the managed environment, install the project, and resume valid artifacts:

```bash
cd ~/del_anim
git pull
bash scripts/lightning.sh --render
```

## Troubleshooting

**`h264_nvenc` unavailable:** The renderer automatically falls back to CPU `libx264`, but that is slower. Confirm the Studio is actually attached to an NVIDIA L4 and that FFmpeg was built with NVENC.

**CUDA reports false:** Recreate the Studio with an L4 or install the matching CUDA PyTorch build from the official PyTorch selector. Do not guess a CUDA wheel version.

**CUDA out of memory while loading LTX-Video:** Set `diffusion.use_cpu_offload: true` in `project.yaml`, then run `shorts3d resume`. This is slower but stays within the L4's memory. Completed bridges remain cached.

**Motion is too chaotic in one bridge:** Simplify only that scene's `video_prompt`, emphasizing one camera move and rigid geometry. This invalidates and regenerates only that bridge.

**Narration service is unreachable:** Run `shorts3d sound` and `shorts3d render`, record the 15 lines from `project.yaml` externally, place an exact 30-second mono/stereo WAV at `assets/audio/narration.wav`, then run `shorts3d assemble`.

**A camera move bends a face:** Reduce that scene's `motion.x`, `motion.y`, and `motion.zoom` in `project.yaml`, then rerun `shorts3d render` and `shorts3d assemble`.

**A prompt creates labels:** Regenerate it. AI-rendered text should never be used; captions are added by this repository.
"# del_anim" 
"# del_anim" 
"# del_anim" 
"# del_anim" 
"# del_anim" 
"# del_anim" 
