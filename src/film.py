"""One frame clock for the public V5 cut. Run via render.py at the repo root."""
from fractions import Fraction
from pathlib import Path
import av
import numpy as np

import astra
import astra_story_first
import astra_training_v3
import astra_open_scale
import astra_parallel
import astra_story_machines
import astra_finale
import astra_story_world
import astra_cues
import astra_learn

FPS = 60
RATE = 44100
SAMPLES = RATE // FPS
COUNT = 10224
# End times are exclusive. Round once to integer frame indices.
SHOTS = [
    (20, astra_story_first.start),
    (25, astra.frame),
    (87, astra_training_v3.frame),
    (102.36, astra_open_scale.frame),
    (117.72, astra_parallel.frame),
    (120, astra_story_machines.frame),
    (129, astra_finale.frame),
    (135, astra_story_machines.frame),
    (149, astra_finale.frame),
    (170.4, astra_story_world.frame),
]


def frame(index):
    if not 0 <= index < COUNT:
        raise ValueError(index)
    draw = next(fn for end, fn in SHOTS if index < round(end * FPS))
    return draw(index / FPS)


def soundtrack(path):
    """Read a user-supplied track locally. The default export is silent."""
    resample = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
    raw = np.zeros((2, COUNT * SAMPLES), dtype=np.float32)
    offset = 0
    with av.open(str(path)) as source:
        for packet in source.decode(audio=0):
            for block in resample.resample(packet):
                n = min(block.samples, raw.shape[1] - offset)
                raw[:, offset:offset+n] = block.to_ndarray()[:, :n]
                offset += n
            if offset == raw.shape[1]:
                break
        for block in resample.resample(None):
            n = min(block.samples, raw.shape[1] - offset)
            raw[:, offset:offset+n] = block.to_ndarray()[:, :n]
            offset += n
    if offset != raw.shape[1]:
        raise ValueError("Please supply at least 170.4 s of audio, starting at time zero.")
    astra_cues.music_motion(raw[:, :57*RATE])
    astra_learn.levels(raw[:, :103*RATE])
    raw *= .94 / max(.94, float(np.abs(raw).max()))
    return raw


def export(dest, start, end, audio=None):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(f"Choose a new output name: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    opts = {"movflags": "+faststart", "movie_timescale": "88200"}
    with av.open(str(dest), "w", format="mp4", options=opts) as container:
        video = container.add_stream("libx264", rate=FPS)
        video.width, video.height, video.pix_fmt = 1920, 1080, "yuv420p"
        video.options = {"crf": "14", "preset": "veryfast"}
        video.codec_context.colorspace = 1
        video.codec_context.color_primaries = 1
        video.codec_context.color_trc = 1
        if audio is not None:
            track = container.add_stream("aac", rate=RATE)
            track.layout, track.bit_rate = "stereo", 288000
            samples = audio[:, start*SAMPLES:end*SAMPLES]
            pos = 0
        converter = av.video.reformatter.VideoReformatter()
        for i in range(end - start):
            image = av.VideoFrame.from_ndarray(frame(start+i), format="bgra")
            image = converter.reformat(image, format="yuv420p", dst_colorspace="ITU709", threads=1)
            image.pts = i
            container.mux(video.encode(image))
            if audio is not None:
                while pos < (i+1)*SAMPLES:
                    buf = np.ascontiguousarray(samples[:, pos:pos+1024])
                    sound = av.AudioFrame.from_ndarray(buf, format="fltp", layout="stereo")
                    sound.sample_rate = RATE
                    sound.time_base, sound.pts = Fraction(1, RATE), pos
                    container.mux(track.encode(sound))
                    pos += sound.samples
            if i % FPS == 0:
                print(f"{i:5d} / {end-start} frames", flush=True)
        container.mux(video.encode())
        if audio is not None:
            container.mux(track.encode())
    print(dest)
