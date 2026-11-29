import asyncio
import base64
import io
import json
import os
import random
import textwrap
import edge_tts
import numpy as np
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from moviepy.editor import (
    AudioFileClip,
    CompositeAudioClip,
    ImageClip,
    concatenate_videoclips,
)

# Ustawienia wideo 9:16 (Full HD Vertical)
WIDTH, HEIGHT = 1080, 1920
VOICE = "en-US-ChristopherNeural"
TEMP_DIR = "temp"
OUTPUT_VIDEO = "output/final_short.mp4"
BG_MUSIC_PATH = "assets/bg_music.mp3"

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


async def generate_voice(text: str, output_path: str):
    communicate = edge_tts.Communicate(text, VOICE, rate="+6%")
    await communicate.save(output_path)


def _draw_procedural_background(prompt: str, output_path: str):
    """Tworzy dynamiczne tło z gradientem i miękkimi poświatami (zamiast czarnego ekranu)."""
    seed = sum(ord(c) for c in prompt)
    rng = random.Random(seed)

    palettes = [
        ((15, 23, 42), (30, 58, 138), (245, 158, 11)),
        ((24, 24, 27), (88, 28, 135), (236, 72, 153)),
        ((17, 24, 39), (6, 78, 59), (16, 185, 129)),
        ((28, 25, 23), (120, 53, 15), (251, 191, 36)),
    ]
    c1, c2, accent = palettes[seed % len(palettes)]

    y_idx = np.linspace(0, 1, HEIGHT)[:, None]
    top_rgb = np.array(c1, dtype=np.float32)
    bot_rgb = np.array(c2, dtype=np.float32)
    grad = (top_rgb * (1 - y_idx) + bot_rgb * y_idx).astype(np.uint8)
    grad_full = np.repeat(grad[:, None, :], WIDTH, axis=1)
    img = Image.fromarray(grad_full, mode="RGB").convert("RGBA")

    glow = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    for _ in range(4):
        cx = rng.randint(150, WIDTH - 150)
        cy = rng.randint(250, HEIGHT - 250)
        r = rng.randint(260, 520)
        alpha = rng.randint(35, 70)
        gdraw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*accent, alpha))

    glow = glow.filter(ImageFilter.GaussianBlur(radius=110))
    img = Image.alpha_composite(img, glow).convert("RGB")
    img.save(output_path, quality=95)


def fetch_scene_image(prompt: str, output_path: str):
    """Generuje obraz przez Gemini generate_content; przy błędzie używa tła proceduralnego."""
    models_to_try = [
        "gemini-2.5-flash-image",
        "gemini-3.6-flash",
    ]
    image_prompt = f"Generate a vertical 9:16 image. {prompt}"

    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=image_prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio="9:16"),
                ),
            )
            candidates = getattr(response, "candidates", None) or []
            for cand in candidates:
                content = getattr(cand, "content", None)
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    inline = getattr(part, "inline_data", None)
                    if inline and getattr(inline, "data", None):
                        raw_bytes = inline.data
                        if isinstance(raw_bytes, str):
                            raw_bytes = base64.b64decode(raw_bytes)
                        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize((WIDTH, HEIGHT))
                        img.save(output_path, quality=95)
                        print(f"Wygenerowano obraz przez {model_name}.")
                        return
        except Exception as e:
            print(f"Model {model_name} nie zwrócił obrazu ({e}).")

    print("Używam proceduralnego tła z poświatą zamiast czarnego ekranu.")
    _draw_procedural_background(prompt, output_path)


def add_subtitles_and_overlay(image_path: str, subtitle: str, scene_idx: int, total_scenes: int, output_path: str):
    """Nakłada winietę, duże napisy z cieniem oraz pasek postępu na dole."""
    img = Image.open(image_path).convert("RGBA").resize((WIDTH, HEIGHT))

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 75))
    img = Image.alpha_composite(img, overlay)

    draw = ImageDraw.Draw(img)

    bar_height = 14
    progress_w = int(WIDTH * (scene_idx / total_scenes))
    draw.rectangle([0, HEIGHT - bar_height, WIDTH, HEIGHT], fill=(255, 255, 255, 60))
    draw.rectangle([0, HEIGHT - bar_height, progress_w, HEIGHT], fill=(255, 204, 0, 255))

    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    font = None
    for fp in font_paths:
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, 74)
            break
    if font is None:
        font = ImageFont.load_default()

    lines = textwrap.wrap(subtitle.upper(), width=20)
    line_height = 92
    total_text_height = len(lines) * line_height
    start_y = (HEIGHT - total_text_height) // 2 + 160

    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        text_w = bbox[2] - bbox[0]
        x = (WIDTH - text_w) // 2
        y = start_y + i * line_height

        draw.text(
            (x, y),
            line,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=8,
            stroke_fill=(0, 0, 0, 255),
        )

    img.convert("RGB").save(output_path, quality=95)


def apply_dynamic_motion(clip: ImageClip, zoom_in: bool = True) -> ImageClip:
    """Naprzemienny ruch kamery: raz zoom-in, raz zoom-out (brak monotonii)."""
    def effect(get_frame, t):
        img = Image.fromarray(get_frame(t))
        base_w, base_h = img.size
        progress = t / clip.duration
        scale = (1.0 + 0.08 * progress) if zoom_in else (1.08 - 0.08 * progress)
        new_w, new_h = int(base_w * scale), int(base_h * scale)
        img_resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        left = (new_w - base_w) // 2
        top = (new_h - base_h) // 2
        img_cropped = img_resized.crop((left, top, left + base_w, top + base_h))
        return np.array(img_cropped)

    return clip.fl(effect)


async def main():
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs("output", exist_ok=True)

    with open("output/story_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    scenes = data["scenes"]
    total_scenes = len(scenes)
    clips = []
    crossfade_dur = 0.35

    for i, scene in enumerate(scenes):
        idx = scene["scene_number"]
        print(f"Przetwarzanie sceny {idx}/{total_scenes}...")

        audio_path = f"{TEMP_DIR}/audio_{idx}.mp3"
        raw_img_path = f"{TEMP_DIR}/raw_{idx}.jpg"
        final_img_path = f"{TEMP_DIR}/frame_{idx}.jpg"

        await generate_voice(scene["narration"], audio_path)
        audio_clip = AudioFileClip(audio_path)
        duration = audio_clip.duration + 0.3

        fetch_scene_image(scene["image_prompt"], raw_img_path)
        add_subtitles_and_overlay(raw_img_path, scene["subtitle"], idx, total_scenes, final_img_path)

        img_clip = ImageClip(final_img_path).set_duration(duration)
        img_clip = apply_dynamic_motion(img_clip, zoom_in=(i % 2 == 0)).set_audio(audio_clip)

        if i > 0:
            img_clip = img_clip.crossfadein(crossfade_dur)

        clips.append(img_clip)

    print("Sklejanie finalnego wideo z przejściami...")
    final_video = concatenate_videoclips(clips, method="compose", padding=-crossfade_dur)

    if os.path.exists(BG_MUSIC_PATH):
        bg_music = AudioFileClip(BG_MUSIC_PATH).volumex(0.12)
        if bg_music.duration < final_video.duration:
            bg_music = bg_music.audio_loop(duration=final_video.duration)
        else:
            bg_music = bg_music.subclip(0, final_video.duration)

        mixed_audio = CompositeAudioClip([final_video.audio, bg_music])
        final_video = final_video.set_audio(mixed_audio)

    final_video.write_videofile(
        OUTPUT_VIDEO,
        fps=30,
        codec="libx264",
        audio_codec="aac",
        threads=4,
        logger=None,
    )
    print(f"Gotowe! Zapisano: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    asyncio.run(main())
