import asyncio
import base64
import io
import json
import math
import os
import random
import edge_tts
import numpy as np
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from moviepy.editor import (
    AudioFileClip,
    ColorClip,
    CompositeAudioClip,
    CompositeVideoClip,
    ImageClip,
    concatenate_videoclips,
)

# Full HD 9:16
WIDTH, HEIGHT = 1080, 1920
FPS = 30
VOICE = "en-US-ChristopherNeural"
TEMP_DIR = "temp"
OUTPUT_VIDEO = "output/final_short.mp4"
BG_MUSIC_PATH = "assets/bg_music.mp3"

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))


def load_font(size: int) -> ImageFont.FreeTypeFont:
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for fp in font_paths:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def wrap_text_safe(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    """Dzieli tekst tak, aby ŻADNA linia nie przekroczyła max_width (zero ucinania na bokach)."""
    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    current = words[0]

    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word

    lines.append(current)

    # Jeśli pojedyncze słowo jest szersze niż max_width, łamiemy je awaryjnie
    final_lines: list[str] = []
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            final_lines.append(line)
        else:
            chunk = ""
            for ch in line:
                test_chunk = chunk + ch
                tb = draw.textbbox((0, 0), test_chunk, font=font)
                if (tb[2] - tb[0]) <= max_width:
                    chunk = test_chunk
                else:
                    if chunk:
                        final_lines.append(chunk)
                    chunk = ch
            if chunk:
                final_lines.append(chunk)

    return final_lines


async def generate_voice_and_timings(text: str, audio_path: str) -> list[dict]:
    """Generuje lektora i zbiera znaczniki czasu słów, aby napisy płynęły z głosem."""
    communicate = edge_tts.Communicate(text, VOICE, rate="+8%", boundary="WordBoundary")
    word_events: list[dict] = []

    with open(audio_path, "wb") as f_audio:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f_audio.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start_sec = chunk["offset"] / 10_000_000.0
                dur_sec = chunk["duration"] / 10_000_000.0
                word_text = chunk["text"].strip()
                if word_text:
                    word_events.append({
                        "word": word_text,
                        "start": start_sec,
                        "end": start_sec + dur_sec,
                    })

    # Grupujemy słowa w krótkie, dynamiczne paczki po 3-4 słowa
    chunks: list[dict] = []
    group_size = 3
    for i in range(0, len(word_events), group_size):
        grp = word_events[i : i + group_size]
        phrase = " ".join(w["word"] for w in grp)
        start_t = grp[0]["start"]
        end_t = grp[-1]["end"]
        chunks.append({
            "text": phrase,
            "start": start_t,
            "end": max(end_t, start_t + 0.35),
        })

    return chunks


def _draw_rich_background(prompt: str, output_path: str):
    """Tworzy żywe, wielowarstwowe tło z gradientem, siatką/promieniami i poświatą."""
    seed = sum(ord(c) for c in prompt)
    rng = random.Random(seed)

    palettes = [
        ((10, 15, 30), (29, 78, 216), (250, 204, 21)),
        ((18, 12, 32), (126, 34, 206), (56, 189, 248)),
        ((12, 25, 24), (15, 118, 110), (251, 146, 60)),
        ((26, 16, 20), (185, 28, 28), (253, 224, 71)),
    ]
    c1, c2, accent = palettes[seed % len(palettes)]

    # Renderujemy w 1.2x większym rozmiarze pod płynny ruch kamery
    big_w, big_h = int(WIDTH * 1.2), int(HEIGHT * 1.2)
    y_idx = np.linspace(0, 1, big_h)[:, None]
    grad = (np.array(c1, dtype=np.float32) * (1 - y_idx) + np.array(c2, dtype=np.float32) * y_idx).astype(np.uint8)
    img = Image.fromarray(np.repeat(grad[:, None, :], big_w, axis=1), mode="RGB").convert("RGBA")

    glow = Image.new("RGBA", (big_w, big_h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    for _ in range(6):
        cx = rng.randint(120, big_w - 120)
        cy = rng.randint(200, big_h - 200)
        r = rng.randint(280, 620)
        gdraw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*accent, rng.randint(45, 90)))

    # Subtelne linie geometryczne dla dynamiki
    for _ in range(5):
        x1, y1 = rng.randint(0, big_w), rng.randint(0, big_h)
        x2, y2 = rng.randint(0, big_w), rng.randint(0, big_h)
        gdraw.line([x1, y1, x2, y2], fill=(255, 255, 255, 28), width=4)

    glow = glow.filter(ImageFilter.GaussianBlur(radius=95))
    img = Image.alpha_composite(img, glow).convert("RGB")
    img.save(output_path, quality=95)


def fetch_scene_image(prompt: str, output_path: str):
    """Generuje obraz przez Gemini; zapisuje w podwyższonej rozdzielczości pod ruch kamery."""
    models_to_try = [
        "gemini-2.5-flash-image",
        "gemini-3.6-flash",
    ]
    image_prompt = f"Generate a high-detail vertical 9:16 image. {prompt}"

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
                        # 1.2x większy kadr pozwala na płynny pan & zoom bez utraty jakości
                        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB").resize(
                            (int(WIDTH * 1.2), int(HEIGHT * 1.2)), Image.Resampling.LANCZOS
                        )
                        img.save(output_path, quality=95)
                        print(f"Wygenerowano obraz przez {model_name}.")
                        return
        except Exception as e:
            print(f"Model {model_name} nie zwrócił obrazu ({e}).")

    print("Używam wielowarstwowego tła z poświatą.")
    _draw_rich_background(prompt, output_path)


def build_moving_background_clip(raw_img_path: str, duration: float, scene_idx: int) -> ImageClip:
    """Tworzy płynny ruch kamery (zoom + pan) na obrazie 1.2x."""
    img_np = np.array(Image.open(raw_img_path).convert("RGB"))
    big_h, big_w, _ = img_np.shape

    # Różne trajektorie ruchu dla każdej sceny
    mode = scene_idx % 4

    def make_frame(t: float) -> np.ndarray:
        p = min(max(t / max(duration, 0.01), 0.0), 1.0)
        # Płynne wygładzenie (ease-in-out)
        ease = 0.5 - 0.5 * math.cos(math.pi * p)

        # Skala okna kadru: od 1.0 (pełny kadr 1.2x) do ~0.85 (zbliżenie)
        crop_scale = (1.0 - 0.14 * ease) if mode in (0, 2) else (0.86 + 0.14 * ease)
        cw = int(WIDTH * crop_scale)
        ch = int(HEIGHT * crop_scale)
        cw = min(cw, big_w)
        ch = min(ch, big_h)

        max_x = max(0, big_w - cw)
        max_y = max(0, big_h - ch)

        if mode == 0:
            x = int(max_x * (0.2 + 0.6 * ease))
            y = int(max_y * (0.2 + 0.5 * ease))
        elif mode == 1:
            x = int(max_x * (0.8 - 0.6 * ease))
            y = int(max_y * (0.3 + 0.4 * ease))
        elif mode == 2:
            x = int(max_x * (0.5 + 0.3 * math.sin(math.pi * ease)))
            y = int(max_y * (0.7 - 0.4 * ease))
        else:
            x = int(max_x * (0.2 + 0.6 * (1.0 - ease)))
            y = int(max_y * 0.45)

        cropped = img_np[y : y + ch, x : x + cw]
        resized = Image.fromarray(cropped).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        return np.array(resized)

    return ImageClip(make_frame, ismask=False).set_duration(duration)


def render_subtitle_overlay_clip(text: str, start: float, end: float, is_top_badge: bool = False) -> ImageClip:
    """Renderuje przezroczysty slajd PNG z napisem zsynchronizowanym z lektorem i bezpiecznymi marginesami."""
    dur = max(0.15, end - start)
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    margin_x = 95
    max_text_w = WIDTH - 2 * margin_x
    font_size = 54 if is_top_badge else 68
    font = load_font(font_size)

    display_text = text.upper() if is_top_badge else text
    lines = wrap_text_safe(draw, display_text, font, max_text_w)

    line_step = int(font_size * 1.28)
    block_h = len(lines) * line_step

    if is_top_badge:
        y_start = 150
    else:
        # Dolna-środkowa strefa bezpieczna dla Shorts / Reels / TikTok
        y_start = int(HEIGHT * 0.66) - (block_h // 2)

    # Półprzezroczyste ciemne tło za napisami dla wysokiej czytelności
    pad_x = 34
    pad_y = 22
    box_left = margin_x - pad_x
    box_right = WIDTH - margin_x + pad_x
    box_top = y_start - pad_y
    box_bottom = y_start + block_h + pad_y

    draw.rounded_rectangle(
        [box_left, box_top, box_right, box_bottom],
        radius=28,
        fill=(0, 0, 0, 145 if not is_top_badge else 175),
    )

    for idx, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        lw = bbox[2] - bbox[0]
        lx = (WIDTH - lw) // 2
        ly = y_start + idx * line_step

        fill_color = (250, 204, 21, 255) if is_top_badge else (255, 255, 255, 255)
        draw.text(
            (lx, ly),
            line,
            font=font,
            fill=fill_color,
            stroke_width=6,
            stroke_fill=(0, 0, 0, 255),
        )

    arr = np.array(overlay)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3].astype(np.float32) / 255.0

    clip = ImageClip(rgb).set_start(start).set_duration(dur)
    mask_clip = ImageClip(alpha, ismask=True).set_start(start).set_duration(dur)
    return clip.set_mask(mask_clip)


async def main():
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs("output", exist_ok=True)

    with open("output/story_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    scenes = data["scenes"]
    total_scenes = len(scenes)
    scene_clips = []

    for i, scene in enumerate(scenes):
        idx = scene["scene_number"]
        print(f"Przetwarzanie sceny {idx}/{total_scenes}...")

        audio_path = f"{TEMP_DIR}/audio_{idx}.mp3"
        raw_img_path = f"{TEMP_DIR}/raw_{idx}.jpg"

        # 1. Głos lektora + znaczniki czasu słów
        word_chunks = await generate_voice_and_timings(scene["narration"], audio_path)
        audio_clip = AudioFileClip(audio_path)
        duration = audio_clip.duration + 0.25

        # 2. Obraz i płynny ruch kamery
        fetch_scene_image(scene["image_prompt"], raw_img_path)
        bg_clip = build_moving_background_clip(raw_img_path, duration, idx)

        # Przyciemnienie całego tła, żeby napisy i detale były czytelne
        dim_clip = ColorClip(size=(WIDTH, HEIGHT), color=(0, 0, 0)).set_opacity(0.28).set_duration(duration)

        overlays = [bg_clip, dim_clip]

        # 3. Stały górny tytuł sceny (krótki badge z bezpiecznym marginesem)
        top_badge = render_subtitle_overlay_clip(
            scene.get("subtitle", ""), start=0.0, end=duration, is_top_badge=True
        )
        overlays.append(top_badge)

        # 4. Napisy płynące z lektorem (po 3 słowa w rytm mowy)
        if word_chunks:
            for ch in word_chunks:
                s_t = max(0.0, ch["start"])
                e_t = min(duration, max(s_t + 0.2, ch["end"] + 0.08))
                overlays.append(render_subtitle_overlay_clip(ch["text"], s_t, e_t, is_top_badge=False))
        else:
            # Awaryjnie podziel narrację na równe kawałki czasowe
            words = scene["narration"].split()
            parts = [" ".join(words[k : k + 3]) for k in range(0, len(words), 3)]
            step = duration / max(len(parts), 1)
            for k, p_text in enumerate(parts):
                overlays.append(render_subtitle_overlay_clip(p_text, k * step, (k + 1) * step, is_top_badge=False))

        scene_comp = CompositeVideoClip(overlays, size=(WIDTH, HEIGHT)).set_duration(duration).set_audio(audio_clip)
        if i > 0:
            scene_comp = scene_comp.crossfadein(0.25)

        scene_clips.append(scene_comp)

    print("Sklejanie finalnego wideo...")
    final_video = concatenate_videoclips(scene_clips, method="compose", padding=-0.25)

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
        fps=FPS,
        codec="libx264",
        audio_codec="aac",
        threads=4,
        logger=None,
    )
    print(f"Gotowe! Zapisano: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    asyncio.run(main())
