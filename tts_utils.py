import asyncio
import os
from typing import Optional

import edge_tts


async def text_to_speech_async(text: str, output_path: str, voice: str = "en-US-JennyNeural") -> None:
    """Convert text to speech and save as MP3."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)


def text_to_speech(text: str, output_path: str, voice: str = "en-US-JennyNeural") -> None:
    """Synchronous wrapper: call to generate audio file."""
    asyncio.run(text_to_speech_async(text, output_path, voice=voice))


if __name__ == "__main__":
    demo_text = "This is a jump pose analysis voice test."
    demo_path = os.path.join("outputs", "tts_demo.mp3")
    print(f"Generating demo TTS to: {demo_path}")
    text_to_speech(demo_text, demo_path)
    print("Done.")
