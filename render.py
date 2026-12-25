"""Render a still, a short clip, or the full 170.4 seconds."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--still", type=float, metavar="SECONDS")
    mode.add_argument("--start", type=float, default=0, metavar="SECONDS")
    parser.add_argument("--end", type=float, default=170.4, metavar="SECONDS")
    parser.add_argument("--audio", type=Path, help="Optional full-length local audio file")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    from film import FPS, COUNT, export, frame, soundtrack

    audio = soundtrack(args.audio) if args.audio else None
    if args.still is not None:
        import cv2
        index = round(args.still * FPS)
        if not 0 <= index < COUNT:
            parser.error("Still frame outside the film")
        dest = args.output or Path(f"out/frame-{index:05}.png")
        if dest.exists() or dest.suffix.lower() not in (".png", ".jpg"):
            parser.error("Choose a new .png or .jpg filename")
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(dest.suffix.lower(), frame(index)[:, :, :3])[1].tofile(str(dest))
        print(dest)
        return
    first, last = round(args.start * FPS), round(args.end * FPS)
    if not 0 <= first < last <= COUNT:
        parser.error("Expected 0 <= start < end <= 170.4")
    output = args.output or Path(f"out/film-{first:05}-{last:05}.mp4")
    if output.suffix.lower() != ".mp4":
        parser.error("Choose a .mp4 filename")
    export(output, first, last, audio)


if __name__ == "__main__":
    main()
