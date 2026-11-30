# Task 2: Image Colorization

## Method

We trained a model to reconstruct each bird photograph in RGB from a grayscale version of the same image. The model uses the ResNet-50 encoder fine-tuned during Task 1, frozen during colorization training, and a multi-scale decoder that produces 224-by-224 RGB predictions. We trained for 30 epochs with L1 loss and AdamW (learning rate 0.0001, weight decay 0.0001, batch size 16), selecting the checkpoint with the lowest validation MAE.

## Results

The selected model reached validation MAE 0.0475. On the held-out test set it achieved MAE 0.0479 and PSNR 22.60 dB. The generated examples preserve the bird's shape and much of its color structure. In the comparison figure, the prediction is less saturated than the reference, especially in the water and some feather regions.

**Figure placeholder:** Insert the grayscale input, colorized prediction, and original RGB image side by side. Download the comparison image from Colab and save it as `report_assets/colorization_comparison.png` before inserting it into the final report.

## Limitations

Colorization is ambiguous because a grayscale image does not uniquely determine the original object's colors. Pixel-wise L1 loss can favor conservative, muted colors when several plausible colors fit the same grayscale input. The reported metrics summarize pixel-level similarity and do not fully measure perceptual realism or color vividness. Future work could compare perceptual or color-aware losses, partially unfreeze the encoder, or evaluate several prediction samples per input.

## Reproducibility

The Task 2 training and evaluation configuration is `configs/colorization.yaml`; the Colab workflow is in `notebooks/colab_runner.ipynb`. The best checkpoint was saved as `outputs/checkpoints/colorization.pt`. Experiment tracking: [W&B run](https://forge.coreweave.com/wandb/malakkhaledd1-ain-shams-university/pixels-to-language/runs/ztjga2g3).

---

**Team report integration note:** This is a report insert draft. Merge it into the final team report and remove this note after adding the actual comparison figure.
