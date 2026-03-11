import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image

import json
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image


class QwenVLDataset(Dataset):
    def __init__(self, json_file, model_wrapper):
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.model_wrapper = model_wrapper

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Extracting based on your TextVQA structure
        image_path = item.get("image") or item.get("file_path")
        question = item.get("question") or item.get("text")
        answer = item.get("answer") or item.get("label")

        # Get tensors
        inputs = self.model_wrapper.prepare_input(image_path, question, answer)

        return {
            "tensors": inputs,
            "metadata": {"image": str(image_path), "question": str(question)}
        }


def collate_fn(batch):
    # Standard Qwen2.5-VL pad token
    PAD_ID = 151643

    metas = [item["metadata"] for item in batch]

    input_ids = torch.nn.utils.rnn.pad_sequence(
        [item["tensors"]["input_ids"][0] for item in batch],
        batch_first=True, padding_value=PAD_ID
    )
    labels = torch.nn.utils.rnn.pad_sequence(
        [item["tensors"]["labels"][0] for item in batch],
        batch_first=True, padding_value=-100
    )

    pixel_values = torch.cat([item["tensors"]["pixel_values"] for item in batch])
    image_grid_thw = torch.cat([item["tensors"]["image_grid_thw"] for item in batch])

    return {
        "input_ids": input_ids,
        "labels": labels,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "attention_mask": (input_ids != PAD_ID).long(),
        "metadata": metas
    }

def collate_fn(batch):
    # 'batch' is now a list of dicts: [{"tensors": ..., "metadata": ...}, ...]

    # 1. Extract metadata list
    metas = [item["metadata"] for item in batch]

    # 2. Pad and stack tensors
    # We reach into item["tensors"] because of the new dict structure above
    input_ids = torch.nn.utils.rnn.pad_sequence(
        [item["tensors"]["input_ids"][0] for item in batch],
        batch_first=True,
        padding_value=151643
    )
    labels = torch.nn.utils.rnn.pad_sequence(
        [item["tensors"]["labels"][0] for item in batch],
        batch_first=True,
        padding_value=-100
    )

    pixel_values = torch.cat([item["tensors"]["pixel_values"] for item in batch])
    image_grid_thw = torch.cat([item["tensors"]["image_grid_thw"] for item in batch])

    return {
        "input_ids": input_ids,
        "labels": labels,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "attention_mask": (input_ids != 151643).long(),
        "metadata": metas  # Now this key will exist for train.py to pop
    }


def build_dataloaders(train_json, val_json, model_wrapper):
    train_dataset = QwenVLDataset(train_json, model_wrapper)
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=collate_fn)

    val_loader = None
    if val_json:
        val_dataset = QwenVLDataset(val_json, model_wrapper)
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader