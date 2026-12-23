from array import array
from collections import Counter

import torch
import torch.utils.data as data
from datasets import load_dataset

class TextDataset(data.Dataset):
    def __init__(
        self,
        mode: str,
        dataset_id: tuple[str, str],
        window_size: int,
        min_freq: int = 1,
        split: str = "train",
        word2idx: dict[str, int] | None = None,
    ) -> None:
        self.mode = mode
        self.window_size = window_size
        self.min_freq = min_freq

        dataset = load_dataset(*dataset_id)
        split_data = dataset[split]
        self.tokenizer = lambda x: x.lower().split()
        self.vocab = Counter()
        for row in split_data:
            sentence = row["text"]
            if sentence.strip():
                self.vocab.update(self.tokenizer(sentence))

        if word2idx is None:
            words = [
                word for word, count in self.vocab.items()
                if count >= min_freq
            ]
            self.word2idx = {
                word: idx for idx, word in enumerate(words)
            }
        else:
            self.word2idx = word2idx.copy()
        self.idx2word = {
            idx: word
                for word, idx in self.word2idx.items()
        }
        self.padding_idx = len(self.word2idx)
        self.samples = array("q") if self.mode == "skip-gram" else []
        for row in split_data:
            sentence = row["text"]
            if not sentence.strip():
                continue
            tokens = self.tokenizer(sentence)

            if self.mode == "skip-gram":
                token_indices = [self.word2idx.get(token) for token in tokens]
                for idx, target_idx in enumerate(token_indices):
                    if target_idx is None:
                        continue
                    for context_idx in range(
                        max(0, idx - self.window_size),
                        min(len(token_indices), idx + self.window_size + 1),
                    ):
                        context_word_idx = token_indices[context_idx]
                        if context_idx != idx and context_word_idx is not None:
                            self.samples.extend((target_idx, context_word_idx))
                continue

            for idx, word in enumerate(tokens):
                if word not in self.word2idx:
                    continue
                context = [
                    tokens[i]
                    for i in range(
                        max(0, idx - self.window_size),
                        min(len(tokens), idx + self.window_size + 1),
                    )
                    if i != idx and tokens[i] in self.word2idx
                ]
                if self.mode == "cbow" and context:
                    self.samples.append((context, word))

    @property
    def vocab_size(self) -> int:
        return len(self.word2idx) + 1

    def __len__(self) -> int:
        if self.mode == "skip-gram":
            return len(self.samples) // 2
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "cbow":
            context, target = self.samples[idx]
            context_indices = [self.word2idx[w] for w in context]
            max_len = 2 * self.window_size
            context_indices += [self.padding_idx] * (max_len - len(context_indices))
            return (
                torch.tensor(context_indices, dtype=torch.long),
                torch.tensor(self.word2idx[target], dtype=torch.long),
            )
        elif self.mode == "skip-gram":
            target_idx = self.samples[2 * idx]
            context_idx = self.samples[2 * idx + 1]
            return (
                torch.tensor(
                    target_idx,
                    dtype=torch.long,
                ),
                torch.tensor(
                    context_idx,
                    dtype=torch.long,
                ),
            )
