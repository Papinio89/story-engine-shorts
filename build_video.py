import asyncio
import base64
import io
import json
import math
import os
import random
import re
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
    VideoClip,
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
    """Dzieli tekst tak, aby ŻADNA linia nie przekroczyła max_width."""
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


def extract_value_callouts(word_events: list[dict], duration: float) -> list[dict]:
    """
    Wyszukuje w słowach narracji liczby/wartości (np. 45, 440, million, billion, 1992, 10%)
    i buduje karty wartości zsynchronizowane z momentem wypowiedzi lektora.
    """
    callouts: list[dict] = []
    keywords_pattern = re.compile(
        r"^(\$?\d[\d,\.]*[kKmMbB%]?|forty|fifty|hundred|thousand|million|billion|\d{4}|minutes?|hours?|days?|years?)$",
        re.IGNORECASE,
    )

    i = 0
    while i < len(word_events):
        w = word_events[i]["word"].strip(".,!?;:\"'")
        if keywords_pattern.match(w):
            # Łączymy sąsiednie słowa wartości, np. "four hundred million" albo "$440 million" albo "45 minutes"
            grp = [word_events[i]]
            j = i + 1
            while j < len(word_events) and len(grp) < 4:
                nw = word_events[j]["word"].strip(".,!?;:\"'")
                if keywords_pattern.match(nw) or nw.lower() in {"of", "a", "an", "per", "in"}:
                    grp.append(word_events[j])
                    j += 1
                else:
                    break

            label = " ".join(x["word"].strip(",.!?") for x in grp).upper()
            # Pomijamy zbyt ogólne pojedyncze przyimki/słowa bez cyfr ani skali
            if len(label) >= 2 and not label.lower() in {"in", "of", "a", "an"}:
                start_t = max(0.0, grp[0]["start"] - 0.05)
                end_t = min(duration, grp[-1]["end"] + 1.15)
                if end_t - start_t >= 0.4:
                    callouts.append({
                        "value": label,
                        "start": start_t,
                        "end": end_t,
                    })
            i = j
        else:
            i += 1

    # Deduplikacja nakładających się kart (maksymalnie 2 na scenę, żeby nie zasłaniały ekranu)
    filtered: list[dict] = []
    for c in callouts:
        if not filtered or c["start"] >= filtered[-1]["end"] + 0.25:
            filtered.append(c)
        if len(filtered) >= 2:
            break
    return filtered


async def generate_voice_and_timings(text: str, audio_path: str) -> tuple[list[dict], list[dict]]:
    """Generuje lektora i zwraca (paczki napisów po 5-6 słów, wstawki wartości/liczb)."""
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

    # Więcej tekstu podczas czytania: paczki po 5-6 słów
    chunks: list[dict] = []
    group_size = 5
    for i in range(0, len(word_events), group_size):
        grp = word_events[i : i + group_size]
        phrase = " ".join(w["word"] for w in grp)
        start_t = grp[0]["start"]
        end_t = grp[-1]["end"]
        chunks.append({
            "text": phrase,
            "start": start_t,
            "end": max(end_t, start_t + 0.45),
        })

    total_est = word_events[-1]["end"] + 0.25 if word_events else 5.0
    callouts = extract_value_callouts(word_events, total_est)
    return chunks, callouts


def _draw_rich_background(seed_text: str, output_path: str, palette_idx: int | None = None):
    """Tworzy żywe, wielowarstwowe tło z gradientem, promieniami i poświatą."""
    seed = sum(ord(c) for c in seed_text)
    rng = random.Random(seed)

    palettes = [
        ((10, 15, 30), (29, 78, 216), (250, 204, 21)),
        ((18, 12, 32), (126, 34, 206), (56, 189, 248)),
        ((12, 25, 24), (15, 118, 110), (251, 146, 60)),
        ((26, 16, 20), (185, 28, 28), (253, 224, 71)),
    ]
    idx = palette_idx if palette_idx is not None else (seed % len(palettes))
    c1, c2, accent = palettes[idx % len(palettes)]

    big_w, big_h = int(WIDTH * 1.2), int(HEIGHT * 1.2)
    y_idx = np.linspace(0, 1, big_h)[:, None]
    grad = (np.array(c1, dtype=np.float32) * (1 - y_idx) + np.array(c2, dtype=np.float32) * y_idx).astype(np.uint8)
    img = Image.fromarray(np.repeat(grad[:, None, :], big_w, axis=1), mode="RGB").convert("RGBA")

    glow = Image.new("RGBA", (big_w, big_h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    for _ in range(7):
        cx = rng.randint(120, big_w - 120)
        cy = rng.randint(200, big_h - 200)
        r = rng.randint(280, 650)
        gdraw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*accent, rng.randint(45, 95)))

    for _ in range(6):
        x1, y1 = rng.randint(0, big_w), rng.randint(0, big_h)
        x2, y2 = rng.randint(0, big_w), rng.randint(0, big_h)
        gdraw.line([x1, y1, x2, y2], fill=(255, 255, 255, 32), width=5)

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


def build_moving_background_clip(raw_img_path: str, duration: float, scene_idx: int) -> VideoClip:
    """Tworzy płynny ruch kamery (zoom + pan) na obrazie 1.2x."""
    img_np = np.array(Image.open(raw_img_path).convert("RGB"))
    big_h, big_w, _ = img_np.shape
    mode = scene_idx % 4

    def make_frame(t: float) -> np.ndarray:
        p = min(max(t / max(duration, 0.01), 0.0), 1.0)
        ease = 0.5 - 0.5 * math.cos(math.pi * p)

        crop_scale = (1.0 - 0.14 * ease) if mode in (0, 2) else (0.86 + 0.14 * ease)
        cw = min(int(WIDTH * crop_scale), big_w)
        ch = min(int(HEIGHT * crop_scale), big_h)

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

    return VideoClip(make_frame, duration=duration)


def _rgba_to_moviepy_clip(overlay: Image.Image, start: float, dur: float) -> ImageClip:
    arr = np.array(overlay)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3].astype(np.float32) / 255.0
    clip = ImageClip(rgb).set_start(start).set_duration(dur)
    mask_clip = ImageClip(alpha, ismask=True).set_start(start).set_duration(dur)
    return clip.set_mask(mask_clip)


def render_subtitle_overlay_clip(text: str, start: float, end: float, is_top_badge: bool = False) -> ImageClip:
    """Renderuje przezroczystą warstwę z większym tekstem podczas czytania i bezpiecznymi marginesami."""
    dur = max(0.2, end - start)
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    margin_x = 85
    max_text_w = WIDTH - 2 * margin_x
    font_size = 52 if is_top_badge else 62
    font = load_font(font_size)

    display_text = text.upper() if is_top_badge else text
    lines = wrap_text_safe(draw, display_text, font, max_text_w)

    line_step = int(font_size * 1.24)
    block_h = len(lines) * line_step

    if is_top_badge:
        y_start = 155
    else:
        y_start = int(HEIGHT * 0.68) - (block_h // 2)

    pad_x = 32
    pad_y = 20
    box_left = margin_x - pad_x
    box_right = WIDTH - margin_x + pad_x
    box_top = y_start - pad_y
    box_bottom = y_start + block_h + pad_y

    draw.rounded_rectangle(
        [box_left, box_top, box_right, box_bottom],
        radius=26,
        fill=(0, 0, 0, 155 if not is_top_badge else 180),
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

    return _rgba_to_moviepy_clip(overlay, start, dur)


def render_value_callout_clip(value_text: str, start: float, end: float, slot_idx: int = 0) -> ImageClip:
    """Tworzy przyciągającą oko kartę/wstawkę z daną wartością lub liczbą."""
    dur = max(0.35, end - start)
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    margin_x = 110
    max_w = WIDTH - 2 * margin_x
    font = load_font(76)
    lines = wrap_text_safe(draw, value_text.upper(), font, max_w - 60)

    line_step = 92
    text_h = len(lines) * line_step
    max_line_w = max((draw.textbbox((0, 0), ln, font=font)[2] - draw.textbbox((0, 0), ln, font=font)[0]) for ln in lines)

    card_w = min(max_w, max_line_w + 80)
    card_h = text_h + 56
    card_x1 = (WIDTH - card_w) // 2
    card_x2 = card_x1 + card_w

    # Dwie możliwe pozycje w górnej-środkowej strefie, żeby nie kolidować z napisami na dole
    y_center = int(HEIGHT * (0.34 if slot_idx % 2 == 0 else 0.42))
    card_y1 = y_center - card_h // 2
    card_y2 = card_y1 + card_h

    # Cień karty
    draw.rounded_rectangle(
        [card_x1 + 8, card_y1 + 10, card_x2 + 8, card_y2 + 10],
        radius=30,
        fill=(0, 0, 0, 140),
    )
    # Kartka z żółtym obramowaniem i ciemnym wnętrzem
    draw.rounded_rectangle(
        [card_x1, card_y1, card_x2, card_y2],
        radius=30,
        fill=(15, 23, 42, 235),
        outline=(250, 204, 21, 255),
        width=6,
    )

    for idx, ln in enumerate(lines):
        bbox = draw.textbbox((0, 0), ln, font=font)
        lw = bbox[2] - bbox[0]
        lx = (WIDTH - lw) // 2
        ly = card_y1 + 28 + idx * line_step
        draw.text(
            (lx, ly),
            ln,
            font=font,
            fill=(250, 204, 21, 255),
            stroke_width=4,
            stroke_fill=(0, 0, 0, 255),
        )

    return _rgba_to_moviepy_clip(overlay, start, dur)


def build_intro_clip(topic_title: str) -> CompositeVideoClip:
    """Tworzy dynamiczne intro (ok. 2.2s) z tytułem historii."""
    dur = 2.2
    bg_path = f"{TEMP_DIR}/intro_bg.jpg"
    _draw_rich_background(topic_title or "INTRO", bg_path, palette_idx=0)
    bg_clip = build_moving_background_clip(bg_path, dur, scene_idx=0)
    dim_clip = ColorClip(size=(WIDTH, HEIGHT), color=(0, 0, 0)).set_opacity(0.35).set_duration(dur)

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    tag_font = load_font(42)
    title_font = load_font(74)
    sub_font = load_font(44)

    tag_text = "TRUE STORY FILE"
    tb = draw.textbbox((0, 0), tag_text, font=tag_font)
    tw = tb[2] - tb[0]
    tag_x1 = (WIDTH - tw) // 2 - 28
    tag_x2 = (WIDTH + tw) // 2 + 28
    draw.rounded_rectangle([tag_x1, 560, tag_x2, 635], radius=20, fill=(250, 204, 21, 255))
    draw.text(((WIDTH - tw) // 2, 572), tag_text, font=tag_font, fill=(15, 23, 42, 255))

    lines = wrap_text_safe(draw, (topic_title or "UNBELIEVABLE MISTAKE").upper(), title_font, WIDTH - 140)
    y = 700
    for ln in lines[:4]:
        lb = draw.textbbox((0, 0), ln, font=title_font)
        lw = lb[2] - lb[0]
        draw.text(
            ((WIDTH - lw) // 2, y),
            ln,
            font=title_font,
            fill=(255, 255, 255, 255),
            stroke_width=7,
            stroke_fill=(0, 0, 0, 255),
        )
        y += 96

    sub_text = "WATCH UNTIL THE END"
    sb = draw.textbbox((0, 0), sub_text, font=sub_font)
    sw = sb[2] - sb[0]
    draw.text(
        ((WIDTH - sw) // 2, y + 60),
        sub_text,
        font=sub_font,
        fill=(250, 204, 21, 255),
        stroke_width=5,
        stroke_fill=(0, 0, 0, 255),
    )

    text_clip = _rgba_to_moviepy_clip(overlay, 0.0, dur)
    return CompositeVideoClip([bg_clip, dim_clip, text_clip], size=(WIDTH, HEIGHT)).set_duration(dur)


def build_outro_clip() -> CompositeVideoClip:
    """Tworzy wyraźne outro (ok. 2.5s) z wezwaniem do akcji."""
    dur = 2.5
    bg_path = f"{TEMP_DIR}/outro_bg.jpg"
    _draw_rich_background("OUTRO", bg_path, palette_idx=2)
    bg_clip = build_moving_background_clip(bg_path, dur, scene_idx=3)
    dim_clip = ColorClip(size=(WIDTH, HEIGHT), color=(0, 0, 0)).set_opacity(0.42).set_duration(dur)

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    main_font = load_font(72)
    sub_font = load_font(48)

    cta_main = "FOLLOW FOR MORE"
    mb = draw.textbbox((0, 0), cta_main, font=main_font)
    mw = mb[2] - mb[0]
    draw.text(
        ((WIDTH - mw) // 2, 780),
        cta_main,
        font=main_font,
        fill=(250, 204, 21, 255),
        stroke_width=7,
        stroke_fill=(0, 0, 0, 255),
    )

    cta_sub = "SAVE & SHARE THIS STORY"
    sb = draw.textbbox((0, 0), cta_sub, font=sub_font)
    sw = sb[2] - sb[0]
    draw.text(
        ((WIDTH - sw) // 2, 895),
        cta_sub,
        font=sub_font,
        fill=(255, 255, 255, 255),
        stroke_width=5,
        stroke_fill=(0, 0, 0, 255),
    )

    text_clip = _rgba_to_moviepy_clip(overlay, 0.0, dur)
    return CompositeVideoClip([bg_clip, dim_clip, text_clip], size=(WIDTH, HEIGHT)).set_duration(dur).fadeout(0.5)


async def main():
    os.makedirs(TEMP_DIR, exist_ok=True)
    os.makedirs("output", exist_ok=True)

    with open("output/story_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    topic_title = data.get("topic", "TRUE STORY")
    scenes = data["scenes"]
    total_scenes = len(scenes)

    all_clips = [build_intro_clip(topic_title)]

    for i, scene in enumerate(scenes):
        idx = scene["scene_number"]
        print(f"Przetwarzanie sceny {idx}/{total_scenes}...")

        audio_path = f"{TEMP_DIR}/audio_{idx}.mp3"
        raw_img_path = f"{TEMP_DIR}/raw_{idx}.jpg"

        word_chunks, callouts = await generate_voice_and_timings(scene["narration"], audio_path)
        audio_clip = AudioFileClip(audio_path)
        duration = audio_clip.duration + 0.25

        fetch_scene_image(scene["image_prompt"], raw_img_path)
        bg_clip = build_moving_background_clip(raw_img_path, duration, idx)
        dim_clip = ColorClip(size=(WIDTH, HEIGHT), color=(0, 0, 0)).set_opacity(0.28).set_duration(duration)

        overlays = [bg_clip, dim_clip]

        # Górny tytuł sceny
        top_badge = render_subtitle_overlay_clip(
            scene.get("subtitle", ""), start=0.0, end=duration, is_top_badge=True
        )
        overlays.append(top_badge)

        # Wstawki z wartościami / liczbami w kluczowych momentach sceny
        for c_idx, c_item in enumerate(callouts):
            c_start = max(0.0, c_item["start"])
            c_end = min(duration, c_item["end"])
            if c_end - c_start >= 0.35:
                overlays.append(render_value_callout_clip(c_item["value"], c_start, c_end, slot_idx=c_idx))

        # Więcej tekstu podczas czytania (paczki po 5 słów)
        if word_chunks:
            for ch in word_chunks:
                s_t = max(0.0, ch["start"])
                e_t = min(duration, max(s_t + 0.25, ch["end"] + 0.1))
                overlays.append(render_subtitle_overlay_clip(ch["text"], s_t, e_t, is_top_badge=False))
        else:
            words = scene["narration"].split()
            parts = [" ".join(words[k : k + 5]) for k in range(0, len(words), 5)]
            step = duration / max(len(parts), 1)
            for k, p_text in enumerate(parts):
                overlays.append(render_subtitle_overlay_clip(p_text, k * step, (k + 1) * step, is_top_badge=False))

        scene_comp = CompositeVideoClip(overlays, size=(WIDTH, HEIGHT)).set_duration(duration).set_audio(audio_clip)
        scene_comp = scene_comp.crossfadein(0.25)
        all_clips.append(scene_comp)

    all_clips.append(build_outro_clip())

    print("Sklejanie finalnego wideo (Intro + Sceny + Outro)...")
    final_video = concatenate_videoclips(all_clips, method="compose", padding=-0.25)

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
