import argparse
from pathlib import Path
from smile_detection.inference.predictor import SmilePredictor
from smile_detection.inference.video_pipeline import run_video

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="0", help="0 for webcam, or path to video file")
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/checkpoints/custom_cnn/best.pt"))
    parser.add_argument("--output", type=Path, default=None, help="Path to save output video (e.g., outputs/videos/demo.mp4)")
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source

    print(f"Loading model from {args.checkpoint}...")
    predictor = SmilePredictor(args.checkpoint)
    
    print(f"Starting video processing from {source}...")
    run_video(source, predictor, args.output)

if __name__ == "__main__":
    main()