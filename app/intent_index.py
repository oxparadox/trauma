import json
import logging
import numpy as np
import openai

from pathlib import Path
from dataclasses import dataclass

from app.config import config
from app.models.models import IntentModel

logger = logging.getLogger(__name__)

EMBEDDINGS_FILE = Path("app/data/embeddings.npy")
INDEX_METADATA_FILE = Path("app/data/index_metadata.json")

def is_other_intent(intent: IntentModel) -> bool:
    """Catch-all topic bucket (`*_general`)."""
    return intent.name.endswith("_general")


@dataclass
class ExampleMapping:
    """Maps an embedding vector to its source intent."""
    intent_name: str
    text: str


@dataclass
class IntentCandidate:
    """Ranked intent candidate with similarity stats."""
    intent: IntentModel
    score: float
    max_similarity: float
    mean_similarity: float
    frequency: float
    votes: int


class IntentIndex:
    """
    Per-example embedding index for intent retrieval.

    Each training example from each intent gets its own embedding vector.
    At search time, the nearest examples are found and a voting mechanism
    determines the top candidate intents.

    Intents without examples (except noMatch) use their description as
    the embedding text to ensure all intents are represented.
    """

    def __init__(self, intents: list[IntentModel], client: openai.OpenAI | None = None):
        self.other_intents: list[IntentModel] = [
            intent for intent in intents if is_other_intent(intent)
        ]
        self.intents: dict[str, IntentModel] = {
            intent.name: intent
            for intent in intents
            if intent.name != "noMatch" and not is_other_intent(intent)
        }
        self.example_mappings: list[ExampleMapping] = []
        self._embeddings_matrix: np.ndarray | None = None
        self._client = client

    @property
    def client(self) -> openai.OpenAI:
        if self._client is None:
            self._client = openai.OpenAI(
                api_key=config.OPENAI_API_KEY,
                timeout=config.OPENAI_TIMEOUT,
                max_retries=2,
            )
        return self._client

    @property
    def is_loaded(self) -> bool:
        return self._embeddings_matrix is not None and len(self.example_mappings) > 0

    def build(self) -> None:
        """Compute embeddings for all examples and build the search index."""
        all_texts: list[str] = []
        self.example_mappings = []

        for intent in self.intents.values():
            # Use examples if available, otherwise fall back to description
            texts = intent.examples if intent.examples else [intent.description]
            for text in texts:
                text = text.strip()
                if text:
                    all_texts.append(text)
                    self.example_mappings.append(
                        ExampleMapping(intent_name=intent.name, text=text)
                    )

        logger.info(
            f"Building index: {len(all_texts)} examples "
            f"from {len(self.intents)} intents"
        )

        # Batch embedding via OpenAI API (max 2048 inputs per call)
        BATCH_SIZE = 2048
        all_embeddings: list[list[float]] = []

        for i in range(0, len(all_texts), BATCH_SIZE):
            batch = all_texts[i:i + BATCH_SIZE]
            response = self.client.embeddings.create(
                model=config.EMBEDDING_MODEL,
                input=batch,
            )
            all_embeddings.extend([d.embedding for d in response.data])

        self._embeddings_matrix = np.array(all_embeddings, dtype=np.float32)

        # L2-normalize for cosine similarity via dot product
        norms = np.linalg.norm(self._embeddings_matrix, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)  # avoid division by zero
        self._embeddings_matrix = self._embeddings_matrix / norms

        logger.info(
            f"Index built: {self._embeddings_matrix.shape[0]} vectors, "
            f"dim={self._embeddings_matrix.shape[1]}"
        )

    def save(
        self,
        embeddings_path: Path = EMBEDDINGS_FILE,
        metadata_path: Path = INDEX_METADATA_FILE,
    ) -> None:
        """Save pre-built index to disk."""
        if self._embeddings_matrix is None:
            raise RuntimeError("Index not built. Call build() first.")

        np.save(str(embeddings_path), self._embeddings_matrix)

        metadata = {
            "model": config.EMBEDDING_MODEL,
            "num_examples": len(self.example_mappings),
            "num_intents": len(self.intents),
            "examples": [
                {"intent_name": m.intent_name, "text": m.text}
                for m in self.example_mappings
            ],
        }
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info(f"Index saved to {embeddings_path} and {metadata_path}")

    def load(
        self,
        embeddings_path: Path = EMBEDDINGS_FILE,
        metadata_path: Path = INDEX_METADATA_FILE,
    ) -> None:
        """Load pre-built index from disk."""
        self._embeddings_matrix = np.load(str(embeddings_path))

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        self.example_mappings = [
            ExampleMapping(intent_name=ex["intent_name"], text=ex["text"])
            for ex in metadata["examples"]
        ]

        logger.info(
            f"Index loaded: {self._embeddings_matrix.shape[0]} vectors, "
            f"model={metadata.get('model', 'unknown')}"
        )

    def search(
        self,
        query: str,
        top_k_examples: int = 20,
        top_k_intents: int = 7,
    ) -> list[IntentCandidate]:
        """
        Find top intent candidates by voting among nearest examples.

        1. Embed the query text
        2. Find top_k_examples nearest training examples by cosine similarity
        3. Vote: count which intents appear most among the top examples
        4. Return top_k_intents IntentModel objects ranked by (votes, max_score)
        """
        if not self.is_loaded:
            raise RuntimeError("Index not loaded. Call build() or load() first.")

        # Embed query
        response = self.client.embeddings.create(
            model=config.EMBEDDING_MODEL,
            input=query,
        )
        query_vec = np.array(response.data[0].embedding, dtype=np.float32)
        query_vec = query_vec / np.linalg.norm(query_vec)

        # Cosine similarity via dot product (vectors are L2-normalized)
        similarities = self._embeddings_matrix @ query_vec
        top_indices = np.argsort(similarities)[::-1][:top_k_examples]

        # Weighted voting by intent with similarity stats
        intent_scores: dict[str, list[float]] = {}

        for idx in top_indices:
            mapping = self.example_mappings[idx]
            score = float(similarities[idx])
            intent_scores.setdefault(mapping.intent_name, []).append(score)

        candidates: list[IntentCandidate] = []
        for intent_name, scores in intent_scores.items():
            if intent_name not in self.intents:
                continue
            votes = len(scores)
            max_similarity = max(scores)
            mean_similarity = sum(scores) / votes
            frequency = votes / top_k_examples
            combined_score = (
                0.5 * max_similarity +
                0.3 * mean_similarity +
                0.2 * frequency
            )
            candidates.append(
                IntentCandidate(
                    intent=self.intents[intent_name],
                    score=combined_score,
                    max_similarity=max_similarity,
                    mean_similarity=mean_similarity,
                    frequency=frequency,
                    votes=votes,
                )
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        candidates = candidates[:top_k_intents]

        # Log retrieval results for debugging
        for candidate in candidates:
            logger.debug(
                "Candidate: %s | score=%.4f | max=%.4f | mean=%.4f | "
                "freq=%.2f | votes=%d",
                candidate.intent.name,
                candidate.score,
                candidate.max_similarity,
                candidate.mean_similarity,
                candidate.frequency,
                candidate.votes,
            )

        return candidates
