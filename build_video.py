import asyncio
import io
import json
import os
import textwrap
import edge_tts
import numpy as np
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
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


def fetch_scene_image(prompt: str, output_path: str):
    """Generuje pionowy obraz 9:16 bezpośrednio przez Google Imagen 3 (GEMINI_API_KEY)."""
    try:
        result = client.models.generate_images(
            model="imagen-3.0-generate-002",
            prompt=prompt,
            config=types.GenerateImagesConfig(
                number_of_images=1,
                output_mime_type="image/jpeg",
                aspect_ratio="9:16",
            ),
        )
        if result.generated_images:
            img_bytes = result.generated_images[0].image.image_bytes
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((WIDTH, HEIGHT))
            img.save(output_path, quality=95)
            print("Wygenerowano obraz przez Imagen 3.")
            return
    except Exception as e:
        print(f"Błąd Imagen 3 ({e}), tworzę tło zastępcze.")

    # Fallback: ciemny gradient zamiast płaskiego czarnego
    img = Image.new("RGB", (WIDTH, HEIGHT), color=(20, 26, 38))
    img.save(output_path)


def add_subtitles_and_overlay(image_path: str, subtitle: str, scene_idx: int, total_scenes: int, output_path: str):
    """Nakłada winietę, duże napisy z cieniem oraz pasek postępu na dole."""
    img = Image.open(image_path).convert("RGBA").resize((WIDTH, HEIGHT))

    # Lekkie przyciemnienie dla czytelności napisów (nie zakrywa obrazu!)
    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 75))
    img = Image.alpha_composite(img, overlay)

    draw = ImageDraw.Draw(img)

    # Pasek postępu na samym dole ekranu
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

        # Mocny czarny obrys + żółto-biały kontrastowy tekst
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
    crossfade_dur = 0.35  # Płynne przenikanie między scenami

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
