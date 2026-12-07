import os
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = Path(os.getenv("WILDLIFE_STORAGE_DIR", str(BASE_DIR)))

def initialize_storage():
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    assets = {
        "models": [
            "wildlife_detector.pt",
            "wildlife_segmenter.pt",
        ],
        "registry": [
            "animal_registry.json",
            "animal_embeddings.npz",
            "project_config.json",
        ],
    }

    for folder, filenames in assets.items():
        source_dir = (
            BASE_DIR / "models"
            if folder == "models"
            else BASE_DIR / "data" / "registry"
        )

        destination_dir = STORAGE_DIR / folder
        destination_dir.mkdir(parents=True, exist_ok=True)

        for filename in filenames:
            source = source_dir / filename
            destination = destination_dir / filename

            if not destination.exists():
                if not source.exists():
                    raise FileNotFoundError(
                        f"Missing source asset: {source}"
                    )

                shutil.copy2(source, destination)
                print("Initialized:", destination)
            else:
                print("Preserved existing:", destination)

    for folder in ["uploads", "outputs"]:
        (STORAGE_DIR / folder).mkdir(parents=True, exist_ok=True)

    required = [
        STORAGE_DIR / "models" / "wildlife_detector.pt",
        STORAGE_DIR / "models" / "wildlife_segmenter.pt",
        STORAGE_DIR / "registry" / "animal_registry.json",
        STORAGE_DIR / "registry" / "animal_embeddings.npz",
        STORAGE_DIR / "registry" / "project_config.json",
    ]

    missing = [str(path) for path in required if not path.is_file()]

    if missing:
        raise FileNotFoundError(
            "Missing persistent assets:\n" + "\n".join(missing)
        )

    print("Persistent storage ready:", STORAGE_DIR)
    return STORAGE_DIR
