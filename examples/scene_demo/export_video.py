"""Export a scene bundle to a self-contained viewer and a portrait H.264 video."""
from __future__ import annotations

import argparse
from base64 import b64decode, b64encode
import json
from pathlib import Path
import shutil
import subprocess

WEB = Path(__file__).resolve().parent / "web"
END_CARD_SECONDS = 3.2


def embed_viewer(scene, source, destination):
    html = (WEB / "index.html").read_text(encoding="utf-8")
    css = (WEB / "style.css").read_text(encoding="utf-8")
    audio = {}
    for key, track in scene["tracks"].items():
        wav = (source / track["file"]).read_bytes()
        audio[key] = "data:audio/wav;base64," + b64encode(wav).decode("ascii")
    payload = json.dumps({"scene": scene, "audio": audio}, separators=(",", ":")).replace("<", "\\u003c")
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>\n{css}\n</style>")
    html = html.replace('<script src="scene.js"></script>', f"<script>window.SCENE_DEMO={payload};</script>\n"
                        + f"<script>\n{(WEB / 'scene.js').read_text(encoding='utf-8')}\n</script>")
    html = html.replace('<script src="player.js"></script>',
                        f"<script>\n{(WEB / 'player.js').read_text(encoding='utf-8')}\n</script>")
    destination.write_text(html, encoding="utf-8")


def export(scene, source, output, *, browser_path, ffmpeg, fps, poster=None):
    from playwright.sync_api import sync_playwright

    audio = source / (scene["program_audio"] or "program.wav")
    if not audio.is_file():
        raise ValueError("Render the scene bundle with its program WAV before exporting video.")
    # Encode exact canvas frames and mux the edited stereo audio on the same clock.
    frame_count = round((scene["duration"] + END_CARD_SECONDS) * fps)
    with sync_playwright() as playwright:
        with playwright.chromium.launch(executable_path=browser_path) as browser:
            page = browser.new_page(viewport={"width": 1080, "height": 1350})
            page.set_content("<canvas id='art' width='1080' height='1350'></canvas>")
            page.add_script_tag(path=WEB / "scene.js")
            page.evaluate("scene => { window.scene = scene; }", scene)
            paint = """t => {
                const canvas = document.getElementById("art");
                SceneGraphics.drawVideo(canvas.getContext("2d"), window.scene, t);
                return canvas.toDataURL("image/png").split(",")[1];
            }"""
            if poster:
                poster.write_bytes(b64decode(page.evaluate(paint, min(1.23, scene["duration"] / 2))))
            args = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "image2pipe", "-framerate", str(fps), "-c:v", "png", "-i", "pipe:0",
                    "-i", str(audio), "-t", f"{frame_count / fps:.8f}", "-af", "apad",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-threads", "5",
                    "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
                    "-movflags", "+faststart", str(output)]
            temporary = output.with_name(output.stem + ".partial" + output.suffix)
            args[-1] = str(temporary)
            try:
                with subprocess.Popen(args, stdin=subprocess.PIPE) as process:
                    try:
                        for i in range(frame_count):
                            process.stdin.write(b64decode(page.evaluate(paint, i / fps)))
                    except BaseException:
                        process.terminate()
                        raise
                    finally:
                        process.stdin.close()
                    if process.wait():
                        raise RuntimeError("FFmpeg did not finish encoding the video.")
                temporary.replace(output)
            finally:
                temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_dir", type=Path)
    parser.add_argument("--output", type=Path, help="Write a portrait H.264 MP4")
    parser.add_argument("--viewer", type=Path, help="Write a portable HTML viewer")
    parser.add_argument("--poster", type=Path, help="Save a PNG cover when exporting video")
    parser.add_argument("--chrome", help="Browser executable, or use Playwright's bundled Chromium")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()
    if not args.output and not args.viewer:
        parser.error("Supply --output or --viewer.")
    if args.output and (not args.ffmpeg or args.fps < 1):
        parser.error("Video export needs FFmpeg and a positive frame rate.")
    source = args.scene_dir.resolve()
    scene = json.loads((source / "scene.json").read_text(encoding="utf-8"))
    for artifact in (args.output, args.viewer, args.poster):
        if artifact:
            artifact.parent.mkdir(parents=True, exist_ok=True)
    if args.viewer:
        embed_viewer(scene, source, args.viewer)
        print(f"Viewer: {args.viewer.resolve()}", flush=True)
    if args.output:
        export(scene, source, args.output, browser_path=args.chrome, ffmpeg=args.ffmpeg, fps=args.fps, poster=args.poster)
        print(f"Video: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
