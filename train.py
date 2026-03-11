import os
import argparse
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import bitsandbytes as bnb
from PIL import Image
from model import QwenVLModel, ModelConfig, LoRAAdapter
from dataloader import build_dataloaders, collate_fn


def log_prediction_to_tb(writer, model_wrapper, batch, global_step, tag="Predictions"):
    model_wrapper.model.eval()
    with torch.no_grad():
        # 1. Clean batch for model (remove metadata)
        infer_batch = {k: v for k, v in batch.items() if k != "metadata"}
        metadata = batch.get("metadata")[0]  # Get the first sample info

        # 2. Generate Prediction
        out = model_wrapper.model.generate(**infer_batch, max_new_tokens=30)
        generated_ids = out[:, infer_batch["input_ids"].shape[1]:]
        prediction = model_wrapper.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # 3. Create a better Visual Plot
        fig, ax = plt.subplots(figsize=(10, 10))
        img = Image.open(metadata["image"])
        ax.imshow(img)

        # We add the Ground Truth (Label) and the AI's attempt
        # 'answer' needs to be passed in your metadata from dataloader.py
        label = metadata.get("answer", "N/A")

        title_text = (
            f"Question: {metadata['question']}\n"
            f"Ground Truth: {label}\n"
            f"AI Prediction: {prediction if prediction.strip() else '[EMPTY BLANK]'}"
        )

        ax.set_title(title_text, fontsize=12, color='darkgreen', loc='left', pad=20)
        ax.axis('off')

        writer.add_figure(tag, fig, global_step)
        plt.close(fig)

    model_wrapper.model.train()
def train():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--val-data", default=None)
    parser.add_argument("--output-dir", default="./checkpoints")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--sample-every", type=int, default=50)  # How often to log images
    parser.add_argument("--save-every", type=int, default=100)
    args = parser.parse_args()

    writer = SummaryWriter(log_dir=os.path.join(args.output_dir, "runs"))

    # Load model with 4-bit/gradient checkpointing for 10GB VRAM
    model_wrapper = QwenVLModel(ModelConfig()).load()
    adapter = LoRAAdapter(model_wrapper.model, rank=args.lora_rank).inject()
    adapter.freeze_base()

    train_loader, val_loader = build_dataloaders(args.data, args.val_data, model_wrapper)
    optimizer = bnb.optim.AdamW8bit(filter(lambda p: p.requires_grad, model_wrapper.model.parameters()), lr=args.lr)

    global_step = 0
    for epoch in range(1, args.epochs + 1):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for step, batch in enumerate(pbar):
            metadata = batch.pop("metadata")
            batch_cuda = {k: v.to(model_wrapper.model.device) for k, v in batch.items() if k != "metadata"}

            loss = model_wrapper.model(**batch_cuda).loss / args.grad_accum
            loss.backward()

            if (step + 1) % args.grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

                writer.add_scalar("Loss/train", loss.item() * args.grad_accum, global_step)

                if global_step % args.sample_every == 0:
                    batch_cuda["metadata"] = metadata
                    log_prediction_to_tb(writer, model_wrapper, batch_cuda, global_step)

                if global_step % args.save_every == 0:
                    adapter.save(os.path.join(args.output_dir, f"step_{global_step}"))

    adapter.save(os.path.join(args.output_dir, "final"))
    writer.close()


if __name__ == "__main__":
    train()