"""Load the CLAP music model once and embed audio clips or text into the same space."""

import torch
from transformers import ClapModel, ClapProcessor

from matching.common import CLAP_MODEL, device

SAMPLE_RATE = 48000

model = None
processor = None


def features_tensor(output):
    """Newer transformers versions wrap the projected features in an output object."""
    if isinstance(output, torch.Tensor):
        return output
    return output.pooler_output


def load():
    global model, processor
    if model is None:
        print("Loading " + CLAP_MODEL + " on " + device())
        model = ClapModel.from_pretrained(CLAP_MODEL).to(device())
        model.eval()
        processor = ClapProcessor.from_pretrained(CLAP_MODEL)


def embed_clips(clips):
    """One normalized vector per audio clip (float32 arrays at 48 kHz)."""
    load()
    inputs = processor(audio=clips, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    inputs = inputs.to(device())
    with torch.no_grad():
        vectors = features_tensor(model.get_audio_features(**inputs))
    return torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()


def embed_texts(texts):
    """One normalized vector per text."""
    load()
    inputs = processor(text=texts, return_tensors="pt", padding=True)
    inputs = inputs.to(device())
    with torch.no_grad():
        vectors = features_tensor(model.get_text_features(**inputs))
    return torch.nn.functional.normalize(vectors, dim=-1).cpu().numpy()
