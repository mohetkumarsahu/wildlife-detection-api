import json
import os
import threading
import tempfile

from datetime import datetime, timezone
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parents[2]
STORAGE_DIR = Path(os.getenv("WILDLIFE_STORAGE_DIR", str(BASE_DIR)))

REGISTRY_PATH = STORAGE_DIR / "registry" / "animal_registry.json"
EMBEDDINGS_PATH = STORAGE_DIR / "registry" / "animal_embeddings.npz"

EMBEDDING_DIMENSION = 768
SIMILARITY_THRESHOLD = 0.85
MAX_EMBEDDINGS_PER_ANIMAL = 10

SPECIES_CODES = {
    "elephant": "ELE",
    "buffalo": "BUF",
    "rhino": "RHI",
    "zebra": "ZEB",
    "leopard": "LEP",
    "wolf": "WOL"
}


class RegistryStore:

    def __init__(self):
        self.lock = threading.RLock()
        self.registry = {"animals": {}, "counters": {}}
        self.embeddings = {}

        self.load()

    @staticmethod
    def normalize(vector):
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)

        if vector.shape[0] != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected {EMBEDDING_DIMENSION} features, "
                f"received {vector.shape[0]}"
            )

        norm = np.linalg.norm(vector)

        if norm == 0 or not np.isfinite(norm):
            raise ValueError("Invalid embedding vector.")

        return vector / norm

    def load(self):
        with self.lock:

            if not REGISTRY_PATH.exists():
                raise FileNotFoundError(REGISTRY_PATH)

            if not EMBEDDINGS_PATH.exists():
                raise FileNotFoundError(EMBEDDINGS_PATH)

            with open(REGISTRY_PATH, "r") as f:
                registry = json.load(f)

            with np.load(
                EMBEDDINGS_PATH,
                allow_pickle=False
            ) as archive:

                embeddings = {
                    key: np.asarray(archive[key], dtype=np.float32).copy()
                    for key in archive.files
                }

            animals = registry.get("animals", {})

            if set(animals) != set(embeddings):
                raise ValueError(
                    "Registry and embedding IDs do not match."
                )

            for animal_id, vectors in embeddings.items():

                if vectors.ndim != 2:
                    raise ValueError(
                        f"Invalid embedding shape for {animal_id}"
                    )

                if vectors.shape[1] != EMBEDDING_DIMENSION:
                    raise ValueError(
                        f"Invalid embedding dimension for {animal_id}"
                    )

                if not np.isfinite(vectors).all():
                    raise ValueError(
                        f"Non-finite embedding values for {animal_id}"
                    )

                norms = np.linalg.norm(vectors, axis=1, keepdims=True)

                if np.any(norms == 0):
                    raise ValueError(
                        f"Zero embedding found for {animal_id}"
                    )

                embeddings[animal_id] = vectors / norms

            self.registry = registry
            self.registry.setdefault("animals", {})
            self.registry.setdefault("counters", {})
            self.embeddings = embeddings

            print(
                f"Loaded {len(self.registry['animals'])} animals "
                f"and {len(self.embeddings)} embedding records."
            )

    def save(self):
        with self.lock:

            REGISTRY_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            EMBEDDINGS_PATH.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            # Write JSON to a temporary file first.
            json_fd, json_temp = tempfile.mkstemp(
                dir=REGISTRY_PATH.parent,
                suffix=".json"
            )

            try:
                with os.fdopen(json_fd, "w") as f:
                    json.dump(self.registry, f, indent=2)

                os.replace(json_temp, REGISTRY_PATH)

            finally:
                if os.path.exists(json_temp):
                    os.remove(json_temp)

            # Write NPZ atomically.
            npz_fd, npz_temp = tempfile.mkstemp(
                dir=EMBEDDINGS_PATH.parent,
                suffix=".npz"
            )
            os.close(npz_fd)

            try:
                np.savez_compressed(
                    npz_temp,
                    **self.embeddings
                )

                os.replace(npz_temp, EMBEDDINGS_PATH)

            finally:
                if os.path.exists(npz_temp):
                    os.remove(npz_temp)

    def create_animal(self, species, embedding):

        code = SPECIES_CODES.get(species.lower())

        if code is None:
            raise ValueError(f"Unsupported species: {species}")

        matching_numbers = [
            int(animal_id.split("-")[1])
            for animal_id in self.registry["animals"]
            if animal_id.startswith(code + "-")
        ]

        existing_counter = self.registry["counters"].get(code, 0)

        if not isinstance(existing_counter, int):
            existing_counter = 0

        next_number = max(
            matching_numbers + [existing_counter]
        ) + 1

        animal_id = f"{code}-{next_number:06d}"

        now = datetime.now(timezone.utc).isoformat()

        self.registry["animals"][animal_id] = {
            "species": species.lower(),
            "first_seen": now,
            "last_seen": now
        }

        self.registry["counters"][code] = next_number

        self.embeddings[animal_id] = np.asarray(
            [embedding],
            dtype=np.float32
        )

        return animal_id

    def identify_animal(
        self,
        species,
        embedding,
        used_ids=None
    ):

        species = species.lower()
        embedding = self.normalize(embedding)

        used_ids = used_ids if used_ids is not None else set()

        with self.lock:

            if species not in SPECIES_CODES:
                raise ValueError(
                    f"Unsupported species: {species}"
                )

            best_id = None
            best_score = -1.0

            for animal_id, record in self.registry["animals"].items():

                if record["species"].lower() != species:
                    continue

                if animal_id in used_ids:
                    continue

                stored = self.embeddings.get(animal_id)

                if stored is None or len(stored) == 0:
                    continue

                # Compare against all stored observations.
                scores = stored @ embedding
                score = float(np.max(scores))

                if score > best_score:
                    best_score = score
                    best_id = animal_id

            if best_id is not None and best_score >= SIMILARITY_THRESHOLD:

                self.registry["animals"][best_id]["last_seen"] = (
                    datetime.now(timezone.utc).isoformat()
                )

                if len(self.embeddings[best_id]) < MAX_EMBEDDINGS_PER_ANIMAL:
                    self.embeddings[best_id] = np.vstack([
                        self.embeddings[best_id],
                        embedding
                    ])

                used_ids.add(best_id)

                return best_id, best_score, "MATCHED"

            new_id = self.create_animal(species, embedding)

            used_ids.add(new_id)

            return new_id, best_score, "NEW"
