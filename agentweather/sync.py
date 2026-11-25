import argparse
from .common import load_environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--register-models", action="store_true")
    parser.add_argument("--download-models", action="store_true")
    args = parser.parse_args()
    load_environment()
    from .cloud import sync, register_models, download_models
    from .data import load_history, features_for
    from .ledger import Ledger
    if args.download_models:
        print("Downloaded model bundle version:", download_models())
        return
    frame, _ = load_history()
    features, _ = features_for(frame)
    sync(Ledger(), frame, features)
    if args.register_models:
        print("Registered experimental model versions:", register_models())
    print("Feature-store upload completed")


if __name__ == "__main__":
    main()
