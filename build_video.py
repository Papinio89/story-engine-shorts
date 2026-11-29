import asyncio
import json
import os
import textwrap
import urllib.parse
import requests
import edge_tts
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from moviepy.editor import (
    AudioFileClip,
    CompositeAudioClip,
    ImageClip,
    concatenate_videoclips,
)

# Ustawienia wideo 9:16 (Full HD Vertical)
WIDTH, HEIGHT = 1080, 1920
VOICE = "en-US-ChristopherNeural"  # Głęboki, profesjonalny głos lektora
TEMP_DIR = "temp"
OUTPUT_VIDEO = "output/final_short.mp4"
BG_MUSIC_PATH = "assets/bg_music.mp3"


async def generate_voice(text: str, output_path: str):
    communicate = edge_tts.Communicate(text, VOICE, rate="+5%")
    await communicate.save(output_path)


def fetch_scene_image(prompt: str, output_path: str):
    """Pobiera darmowy obraz AI 9:16 z Pollinations (z fallbackiem na ciemne tło)."""
    encoded_prompt = urllib.parse.quote(prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width={WIDTH}&height={HEIGHT}&nologo=true&seed={os.urandom(2).hex()}"
    try:
        resp = requests.get(url, timeout=45)
        if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image"):
            with open(output_path, "wb") as f:
                f.write(resp.content)
            return
    except Exception as e:
        print(f"Błąd pobierania obrazu ({e}), używam tła zastępczego.")

    # Fallback: ciemne tło gradientowe
    img = Image.new("RGB", (WIDTH, HEIGHT), color=(18, 22, 30))
    img.save(output_path)


def add_subtitles_and_overlay(image_path: str, subtitle: str, output_path: str):
    """Nakłada przyciemnienie i duże, czytelne napisy na środek ekranu."""
    img = Image.open(image_path).convert("RGBA").resize((WIDTH, HEIGHT))

    # Lekka winieta / przyciemnienie dla czytelności napisów
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 85))
    img = Image.alpha_composite(img, overlay)

    draw = ImageDraw.Draw(img)

    # Ładowanie czcionki systemowej Linuxa (GitHub Actions Ubuntu)
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    font = None
    for fp in font_paths:
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, 68)
            break
    if font is None:
        font = ImageFont.load_default()

    # Zawijanie tekstu do max 22 znaków w linii
    lines = textwrap.wrap(subtitle.upper(), width=22)
    line_height = 85
    total_text_height = len(lines) * line_height
    start_y = (HEIGHT - total_text_height) // 2 + 120

    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        text_w = bbox[2] - bbox[0]
        x = (WIDTH - text_w) // 2
        y = start_y + i * line_height

        # Czarny obrys (stroke) + biały tekst
        draw.text(
            (x, y),
            line,
            font=font,
            fill=(255, 255, 255, 255),
            stroke_width=6,
            stroke_fill=(0, 0, 0, 255),
        )

    img.convert("RGB").save(output_path, quality=95)


def apply_zoom_effect(clip: ImageClip, zoom_ratio: float = 0.06) -> ImageClip:
    """Płynny efekt powolnego przybliżenia (Ken Burns) na obrazie."""
    def effect(get_frame, t):
        img = Image.fromarray(get_frame(t))
        base_w, base_h = img.size
        scale = 1 + zoom_ratio * (t / clip.duration)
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

    clips = []
    for scene in data["scenes"]:
        idx = scene["scene_number"]
        print(f"Przetwarzanie sceny {idx}...")

        audio_path = f"{TEMP_DIR}/audio_{idx}.mp3"
        raw_img_path = f"{TEMP_DIR}/raw_{idx}.jpg"
        final_img_path = f"{TEMP_DIR}/frame_{idx}.jpg"

        # 1. Generowanie głosu
        await generate_voice(scene["narration"], audio_path)
        audio_clip = AudioFileClip(audio_path)
        duration = audio_clip.duration + 0.25  # Krótka pauza między zdaniami

        # 2. Pobranie obrazu i nałożenie napisów
        fetch_scene_image(scene["image_prompt"], raw_img_path)
        add_subtitles_and_overlay(raw_img_path, scene["subtitle"], final_img_path)

        # 3. Złożenie klipu wideo z ruchem kamery
        img_clip = ImageClip(final_img_path).set_duration(duration)
        img_clip = apply_zoom_effect(img_clip).set_audio(audio_clip)
        clips.append(img_clip)

    print("Sklejanie finalnego wideo...")
    final_video = concatenate_videoclips(clips, method="compose")

    # Dodanie cichej muzyki w tle (jeśli wrzucisz plik assets/bg_music.mp3)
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
