# /// script
# requires-python = "==3.11"
# dependencies = [
#     "audiocraft",
#     "torch",
#     "torchvision",
#     "torchaudio",
# ]
# [tool.uv.sources]
# torch = { index = "pytorch" }
# torchvision = { index = "pytorch" }
# torchaudio = { index = "pytorch" }
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu118"
# explicit = true
# ///

from audiocraft.models import MusicGen
from audiocraft.data.audio import audio_write
import torch

# Load model (small is fast, medium is better quality)
model = MusicGen.get_pretrained('facebook/musicgen-small')

# Set track parameters
model.set_generation_params(duration=30) 

# Instrumental prompt: No vocals
descriptions = ['drums, bass, and fiddle, celtic rock, 130 bpm, instrumental only, no vocals']

print("Generating 30s backing track...")
wav = model.generate(descriptions)

# Write to WAV for REAPER
for idx, one_wav in enumerate(wav):
    audio_write(f'backing_track_{idx}', one_wav.cpu(), model.sample_rate, strategy="loudness")

print("Done. Drag backing_track_0.wav into REAPER.")