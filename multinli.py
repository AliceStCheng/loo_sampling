import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
import numpy as np


class MNLIWrapper:
    def __init__(self, model_name="bert-base-uncased", device="cpu", seed=0, batch_size=32, max_length=128):
        self.seed = seed
        self.batch_size = batch_size
        self.device = device

        # Load MultiNLI dataset (GLUE version)
        self.dataset = load_dataset("glue", "mnli")

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Number of classes
        self.n_classes = 3  # entailment, neutral, contradiction

        # Map labels for clarity
        self.label_names = ["entailment", "neutral", "contradiction"]

        # Define confounder/domain: matched=0, mismatched=1
        # For finer granularity, use the original MNLI release which has per-genre annotations
        self.domain_map = {
            "validation_matched": 0,
            "validation_mismatched": 1,
            "test_matched": 0,
            "test_mismatched": 1,
            "train": 0,  # training = matched by default
        }

        # Preprocess splits
        self.train_dataset = self._preprocess(self.dataset["train"], "train", max_length)
        self.val_dataset = self._preprocess(self.dataset["validation_matched"], "validation_matched", max_length)
        self.test_matched_dataset = self._preprocess(self.dataset["validation_matched"], "test_matched", max_length)
        self.test_mismatched_dataset = self._preprocess(self.dataset["validation_mismatched"], "test_mismatched", max_length)

        # Group info (label + domain)
        self.train_groups = self._make_groups(self.train_dataset)
        self.val_groups = self._make_groups(self.val_dataset)
        self.test_matched_groups = self._make_groups(self.test_matched_dataset)
        self.test_mismatched_groups = self._make_groups(self.test_mismatched_dataset)

        # Generators for reproducibility
        g = torch.Generator()
        g.manual_seed(self.seed)

        # Dataloaders
        self.trainloader = DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, generator=g) # double check
        self.valloader = DataLoader(self.val_dataset, batch_size=128, shuffle=False, generator=g) # double check
        self.test_matched_loader = DataLoader(self.test_matched_dataset, batch_size=128, shuffle=False, generator=g) # double check
        self.test_mismatched_loader = DataLoader(self.test_mismatched_dataset, batch_size=128, shuffle=False, generator=g) # double check

    def _preprocess(self, split, split_name, max_length):
        """Tokenize and attach domain info"""

        def tokenize_fn(batch):
            return self.tokenizer(
                batch["premise"],
                batch["hypothesis"],
                padding="max_length",
                truncation=True,
                max_length=max_length,
            )

        encoded = split.map(tokenize_fn, batched=True)
        encoded = encoded.add_column("domain", [self.domain_map[split_name]] * len(encoded))
        encoded.set_format(type="torch", columns=["input_ids", "attention_mask", "label", "domain"])
        return encoded

    def _make_groups(self, dataset):
        """Combine label and domain into a single group index"""
        y = np.array(dataset["label"])
        d = np.array(dataset["domain"])
        n_groups = self.n_classes * 2  # 3 labels × 2 domains
        groups = (y * 2 + d).astype(int)
        return groups


# Example of usage
if __name__ == "__main__":
    mnli = MNLIWrapper(batch_size=16)
    for batch in mnli.trainloader:
        print(batch["input_ids"].shape, batch["label"].shape, batch["domain"].shape)
        break

    print("Train groups example:", mnli.train_groups[:10])
