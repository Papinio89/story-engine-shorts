import os
import json
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

PROMPT = """
Find ONE fascinating, lesser-known true story from business, technology, finance, or history 
(e.g., a billion-dollar mistake, an accidental invention, or a dramatic company collapse).
Verify all dates, names, and numbers using Google Search across at least two reliable sources.

Return ONLY valid JSON with the following structure:
{
  "topic": "Short internal title",
  "sources": ["url1", "url2"],
  "youtube_title": "Catchy title under 60 chars #shorts",
  "social_caption": "Engaging 2-sentence hook + question for comments (no links)",
  "scenes": [
    {
      "scene_number": 1,
      "narration": "Hook sentence (max 15 words, dramatic and clear).",
      "subtitle": "SHORT UPPERCASE SUBTITLE",
      "image_prompt": "Cinematic vertical 9:16 illustration/photo of [subject], dramatic lighting, moody atmosphere, no text, no words, no letters, 8k",
      "veo_video_prompt": "Slow cinematic camera push-in on [subject], moody dramatic lighting, photorealistic, 4k, strictly no text, no captions, no watermarks"
    }
  ]
}
Create exactly 5 scenes totaling around 110-130 words of narration (approx. 45-50 seconds spoken).
"""

response = client.models.generate_content(
    model="gemini-3.6-flash",
    contents=PROMPT,
    config=types.GenerateContentConfig(
        tools=[types.Tool(google_search=types.GoogleSearch())],
        response_mime_type="application/json",
        temperature=0.7
    )
)

os.makedirs("output", exist_ok=True)
with open("output/story_data.json", "w", encoding="utf-8") as f:
    f.write(response.text)

print("Scenariusz wygenerowany i zapisany.")
