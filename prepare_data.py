"""Prepare BPE tokenizer and memory-mapped train/val datasets for ALM_v0_L.

Zero external downloads: reads local text files from data/raw_text/, trains a
4,096-vocab Byte-Level BPE tokenizer with custom special tokens, repeats
my_writing.txt 25x so custom <|think|> examples make up ~25% of the corpus,
and writes uint16 memory-mapped data/train.bin (90%) and data/val.bin (10%).
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

# Paths resolved relative to this script (ALM_v0_L/)
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw_text"
ARTICLES_PATH = RAW_DIR / "articles.txt"
MY_WRITING_PATH = RAW_DIR / "my_writing.txt"
TOKENIZER_PATH = BASE_DIR / "tokenizer" / "bpe_4k.json"
TRAIN_BIN_PATH = BASE_DIR / "data" / "train.bin"
VAL_BIN_PATH = BASE_DIR / "data" / "val.bin"

# Tokenizer & dataset configuration
VOCAB_SIZE = 4096
SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|think|>",
    "<|/think|>",
]
EOS_TOKEN = "<|eos|>"
MY_WRITING_REPEAT = 25
TRAIN_SPLIT = 0.90
ARTICLE_CHUNK_CHARS = 4000
RANDOM_SEED = 42


def normalize_text(text: str) -> str:
    """Normalize CRLF/CR line endings to LF."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def load_my_writing_docs(path: Path) -> list[str]:
    """Load documents from my_writing.txt (already delimited by <|eos|>)."""
    raw = normalize_text(path.read_text(encoding="utf-8"))
    docs = [doc.strip() for doc in raw.split(EOS_TOKEN) if doc.strip()]
    return docs


def load_article_docs(path: Path, target_chunk_chars: int = ARTICLE_CHUNK_CHARS) -> list[str]:
    """Load articles.txt and group paragraphs into coherent document chunks."""
    raw = normalize_text(path.read_text(encoding="utf-8"))
    paragraphs = [p.strip() for p in raw.split("\n\n") if p.strip()]

    docs: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        if current and current_len + len(para) + 2 > target_chunk_chars:
            docs.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += len(para) + 2

    if current:
        docs.append("\n\n".join(current))

    return docs


def train_bpe_tokenizer(docs: list[str], save_path: Path) -> Tokenizer:
    """Train a Byte-Level BPE tokenizer locally and save to save_path."""
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    # Stream documents terminated with <|eos|> so the trainer sees clean boundaries
    def doc_iterator():
        for doc in docs:
            yield f"{doc}\n{EOS_TOKEN}\n"

    tokenizer.train_from_iterator(doc_iterator(), trainer=trainer)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(save_path))
    return tokenizer


def verify_special_tokens(tokenizer: Tokenizer) -> None:
    """Verify <|think|>, <|/think|>, and <|eos|> encode as single token IDs."""
    print("\n--- Special Token Verification ---")
    for tok in ("<|think|>", "<|/think|>", "<|eos|>"):
        ids = tokenizer.encode(tok).ids
        tok_id = tokenizer.token_to_id(tok)
        print(f"  {tok:<10} -> ids={ids} (vocab_id={tok_id})")
        assert len(ids) == 1 and ids[0] == tok_id, (
            f"Expected {tok} to encode as single ID [{tok_id}], got {ids}"
        )

    sample = "Prompt: Test\n<|think|>\n1. Reason.\n<|/think|>\nAnswer.<|eos|>"
    sample_ids = tokenizer.encode(sample).ids
    think_id = tokenizer.token_to_id("<|think|>")
    end_think_id = tokenizer.token_to_id("<|/think|>")
    eos_id = tokenizer.token_to_id("<|eos|>")

    assert think_id in sample_ids, "<|think|> ID missing from encoded sample!"
    assert end_think_id in sample_ids, "<|/think|> ID missing from encoded sample!"
    assert eos_id in sample_ids, "<|eos|> ID missing from encoded sample!"
    assert tokenizer.decode(sample_ids, skip_special_tokens=False) == sample, (
        "Round-trip decode mismatch on sample sequence!"
    )
    print("  Sample round-trip and inline special-token check: PASSED")


def write_memmap_uint16(path: Path, token_ids: np.ndarray) -> None:
    """Write a 1D uint16 numpy array to disk via np.memmap."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(path, dtype=np.uint16, mode="w+", shape=(len(token_ids),))
    mm[:] = token_ids
    mm.flush()
    del mm


def main() -> None:
    if not ARTICLES_PATH.exists():
        raise FileNotFoundError(f"Missing {ARTICLES_PATH}")
    if not MY_WRITING_PATH.exists():
        raise FileNotFoundError(f"Missing {MY_WRITING_PATH}")

    print("Loading raw text files...")
    article_docs = load_article_docs(ARTICLES_PATH)
    my_writing_docs = load_my_writing_docs(MY_WRITING_PATH)

    articles_bytes = sum(len(d.encode("utf-8")) for d in article_docs)
    my_writing_bytes_once = sum(len(d.encode("utf-8")) for d in my_writing_docs)
    my_writing_bytes_repeated = my_writing_bytes_once * MY_WRITING_REPEAT
    total_compiled_bytes = articles_bytes + my_writing_bytes_repeated

    print(f"  articles.txt:   {len(article_docs):,} chunks  ({articles_bytes / (1024 * 1024):.3f} MB)")
    print(
        f"  my_writing.txt: {len(my_writing_docs):,} docs x {MY_WRITING_REPEAT} = "
        f"{len(my_writing_docs) * MY_WRITING_REPEAT:,} docs "
        f"({my_writing_bytes_repeated / (1024 * 1024):.3f} MB, "
        f"{100.0 * my_writing_bytes_repeated / total_compiled_bytes:.1f}% of compiled text)"
    )

    # Combine documents (repeating my_writing.txt 25x) and shuffle deterministically
    # so both train.bin (90%) and val.bin (10%) contain the same ~25% custom ratio.
    compiled_docs = article_docs + (my_writing_docs * MY_WRITING_REPEAT)
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(compiled_docs)

    print(f"\nTraining Byte-Level BPE tokenizer (vocab_size={VOCAB_SIZE})...")
    tokenizer = train_bpe_tokenizer(compiled_docs, TOKENIZER_PATH)
    print(f"  Saved tokenizer to: {TOKENIZER_PATH} (actual vocab size: {tokenizer.get_vocab_size()})")

    # Reload from disk to verify saved artifact behaves identically
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    verify_special_tokens(tokenizer)

    print("\nEncoding compiled corpus...")
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    all_token_ids: list[int] = []
    for doc in compiled_docs:
        ids = tokenizer.encode(doc).ids
        all_token_ids.extend(ids)
        all_token_ids.append(eos_id)

    total_tokens = len(all_token_ids)
    max_id = max(all_token_ids)
    assert max_id < 65536, f"Token ID {max_id} exceeds uint16 range!"

    tokens_arr = np.array(all_token_ids, dtype=np.uint16)
    split_idx = int(total_tokens * TRAIN_SPLIT)
    train_tokens = tokens_arr[:split_idx]
    val_tokens = tokens_arr[split_idx:]

    write_memmap_uint16(TRAIN_BIN_PATH, train_tokens)
    write_memmap_uint16(VAL_BIN_PATH, val_tokens)

    print("\n--- Dataset Summary ---")
    print(f"  Total compiled text processed: {total_compiled_bytes / (1024 * 1024):.2f} MB")
    print(f"  Total tokens processed:        {total_tokens:,}")
    print(
        f"  train.bin (90%):               {len(train_tokens):,} tokens "
        f"({TRAIN_BIN_PATH.stat().st_size / (1024 * 1024):.2f} MB)"
    )
    print(
        f"  val.bin   (10%):               {len(val_tokens):,} tokens "
        f"({VAL_BIN_PATH.stat().st_size / (1024 * 1024):.2f} MB)"
    )


if __name__ == "__main__":
    main()
