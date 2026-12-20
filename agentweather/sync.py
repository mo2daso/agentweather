import argparse
from .common import load_environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--register-models", action="store_true")
    parser.add_argument("--download-models", action="store_true")
    parser.add_argument("--verify-download", action="store_true")
    parser.add_argument("--export-bundle", metavar="DIRECTORY")
    parser.add_argument("--prepared-bundle", metavar="DIRECTORY")
    args = parser.parse_args()
    load_environment()
    from .cloud import sync, register_models, download_models
    if args.export_bundle:
        from .cloud import export_bundle, verify_bundle
        from pathlib import Path
        export_bundle(args.export_bundle)
        verify_bundle(Path(args.export_bundle))
        print("Verified portable model bundle:", args.export_bundle)
        return
    from .data import load_history, features_for
    from .ledger import Ledger
    if args.download_models or args.verify_download:
        print("Verified model bundle version:", download_models(verify_only=args.verify_download))
        return
    frame, _ = load_history()
    features, _ = features_for(frame)
    sync(Ledger(), frame, features)
    if args.register_models:
        print("Registered experimental model versions:", register_models(args.prepared_bundle))
    print("Feature-store upload completed")


if __name__ == "__main__":
    main()
