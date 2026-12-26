import argparse
import sys
from .config import ensure_dirs, INSTRUMENT_LABELS, CLIP_DURATION
from .audio_io import list_input_devices, record_sample, import_audio_file
from .train import train_classifier
from .predict import recognize_live, confirm_if_uncertain
from .separate import separate_file


def main():
    ensure_dirs()
    parser = argparse.ArgumentParser(description="StemLab — Offline Instrument Recognition & Separation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("devices", help="List audio input devices")

    p_rec = sub.add_parser("record", help="Record labelled samples")
    p_rec.add_argument("label", choices=INSTRUMENT_LABELS)
    p_rec.add_argument("--duration", type=float, default=CLIP_DURATION)
    p_rec.add_argument("--count", type=int, default=1)
    p_rec.add_argument("--device", type=int, default=None)

    p_imp = sub.add_parser("import", help="Import an audio file as a sample")
    p_imp.add_argument("label", choices=INSTRUMENT_LABELS)
    p_imp.add_argument("path")

    sub.add_parser("train", help="Train classifier from recorded samples")

    p_pred = sub.add_parser("predict", help="Recognize instrument from live input")
    p_pred.add_argument("--duration", type=float, default=CLIP_DURATION)
    p_pred.add_argument("--device", type=int, default=None)
    p_pred.add_argument("--no-confirm", action="store_true")

    p_sep = sub.add_parser("separate", help="Separate a mixed audio file into 4 stems")
    p_sep.add_argument("input", help="Path to mixed audio file (wav/flac/ogg)")
    p_sep.add_argument("--output-dir", default="stems",
                       help="Directory to write stems (default: stems/)")
    p_sep.add_argument("--device", default="cpu",
                       help="Device: cpu or cuda (default: cpu)")

    args = parser.parse_args()

    if args.cmd == "devices":
        devs = list_input_devices()
        for idx, name, ch, sr in devs:
            print(f"[{idx}] {name}  (channels={ch}, default_sr={sr})")

    elif args.cmd == "record":
        for i in range(args.count):
            if args.count > 1:
                print(f"\n--- Clip {i+1}/{args.count} ---")
            record_sample(args.label, args.duration, device=args.device)

    elif args.cmd == "import":
        import_audio_file(args.label, args.path)

    elif args.cmd == "train":
        train_classifier()

    elif args.cmd == "predict":
        label, conf, probs = recognize_live(args.duration, device=args.device)
        if args.no_confirm:
            print(f"Prediction: {label} (confidence: {conf:.2%})")
        else:
            confirm_if_uncertain(label, conf, probs)

    elif args.cmd == "separate":
        separate_file(args.input, args.output_dir, device=args.device)


if __name__ == "__main__":
    main()