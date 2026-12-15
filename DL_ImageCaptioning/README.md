# Caption Crusaders: Image Captioning with CNN + LSTM (Flickr8k)

**Team Members:** Richmond Ballesteros, Eric Truong

**Class:** CS 7643 Deep Learning

**Term:** Fall 2026

This project generates one-sentence English captions for photos and measures what visual attention adds. A ResNet-101 pretrained on ImageNet turns each image into a 14×14 grid of region features. An LSTM decoder then writes the caption one word at a time. We compare two decoders that are otherwise identical:

* **Attention model** (Show, Attend and Tell style): at every word, soft attention chooses which image regions to look at.
* **No-attention baseline** (Show and Tell style): the decoder sees a single averaged image vector, only once, before the first word.

Both models are trained on Flickr8k with the same data, vocabulary and training procedure. They are compared on BLEU-1 to BLEU-4 and by caption length, and we also look at attention maps, failure cases and gendered-word bias.

## Results

Test set (1,000 images, official Flickr8k split). Scores are BLEU on a 0–100 scale against all five reference captions, computed with pycocoevalcap. Beam size was chosen per model on the validation set.

|Model|Encoder|Beam|BLEU-1|BLEU-2|BLEU-3|BLEU-4|
|-|-|-|-|-|-|-|
|Attention|frozen|3|67.73|50.12|35.77|25.12|
|**Attention**|**fine-tuned layer4**|3|**68.54**|**51.27**|**36.84**|**25.86**|
|Baseline|frozen|5|62.50|44.90|31.61|21.82|
|Baseline|fine-tuned layer4|5|64.18|46.69|32.85|22.59|
|Xu et al. 2015, soft attention (reported)|VGG|–|67.0|44.8|29.9|19.5|

Attention improves BLEU-4 by about 3.3 points over the baseline. The other analyses (BLEU by caption length, beam size, learning curves, attention maps, failure cases and gendered words) are in `runs/` and in our report.

## Repository layout

```
src/
  preprocess.py         caption cleaning, train/val/test split, vocabulary, caption encoding
  dataset.py            PyTorch Dataset and DataLoaders (raw images or cached features)
  cache\_features.py     extracts and caches ResNet-101 features (196 x 2048 per image)
  models.py             encoder, soft attention, attention and baseline decoders, loss
  models.ipynb          parameter counts and sanity checks (shapes, masking, overfitting a tiny batch, cache vs. encoder)
  Train and Eval.ipynb  training, hyperparameter search, fine-tuning, beam search, evaluation and all figures/tables
runs/
  test\_bleu.csv, bleu\_by\_length.csv, hyperparameter\_sweep.csv,
  failure\_stats.csv, gender\_rates.csv, results.json
  test\_captions.tsv     generated captions from both models for every test image
  figures/              every figure, as PNG and PDF
environment.yml
```

### Our code vs. external code

We wrote all code in `src/`: data pipeline, vocabulary, both decoders, the attention module, the training loop, greedy and beam search decoding, and all evaluation and analysis. We use these external components:

* **torchvision** ResNet-101 with ImageNet weights (`IMAGENET1K\_V2`) as the encoder
* **pycocoevalcap** for the BLEU score
* PyTorch, NumPy, pandas, Matplotlib and Pillow

## Environment

1. Create the environment:

```bash
   conda env create -f environment.yml
   conda activate caption-crusaders
   ```

2. Install PyTorch separately, since the right build depends on your OS and GPU.
Our results were produced with **torch 2.14.1 + CUDA 13.0** on an NVIDIA RTX 5090:

```bash
   pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130
   ```

   For other GPUs or CPU-only machines, use the selector at https://pytorch.org/get-started/locally/.
Check that the GPU is visible:

```bash
   python -c "import torch; print(torch.\_\_version\_\_, torch.cuda.is\_available())"
   ```

## Data setup

1. Download Flickr8k from the [Kaggle mirror](https://www.kaggle.com/datasets/adityajn105/flickr8k) and put `Images/` and `captions.txt` in `data/flickr8k/`.
2. Put the official split files in `data/flickr8k/splits/`:
`Flickr\_8k.trainImages.txt`, `Flickr\_8k.devImages.txt`, `Flickr\_8k.testImages.txt`.
The Kaggle mirror does not include them. They are in `Flickr8k\_text.zip` in the
[Flickr8k release of jbrownlee/Datasets](https://github.com/jbrownlee/Datasets/releases).
3. `data/` is in `.gitignore`: the images are for research use only and can't be redistributed.

Expected layout:

```
data/flickr8k/
  Images/          8,091 .jpg files
  captions.txt
  splits/          the three Flickr\_8k.\*Images.txt files
```

## Run order

```bash
python src/preprocess.py --captions data/flickr8k/captions.txt --split\_dir data/flickr8k/splits
python src/cache\_features.py --image\_dir data/flickr8k/Images   # about 6.5 GB of features
```

`preprocess.py` writes `data/processed/` (vocabulary, encoded captions, and `stats.json` with dataset statistics). `cache\_features.py` writes `data/processed/features/`.

Then run the notebooks:

1. `src/models.ipynb`: sanity checks for the models in `src/models.py`. These run on random tensors, so they work without the dataset; the real-data checks are skipped if `data/processed/` is missing.
2. `src/Train and Eval.ipynb`: trains both models, runs every experiment, and writes all tables and figures to `runs/`.

### Re-running training

Model checkpoints are not in the repository because of their size. Running `Train and Eval.ipynb` therefore trains everything from scratch and saves checkpoints to `runs/checkpoints/`: 10 frozen-encoder runs (5 settings per model) plus 2 fine-tuning runs. On later runs, existing checkpoints are loaded instead of retrained.

The settings are in the `CFG` cell at the top of the notebook:

|Flag|Default|Effect|
|-|-|-|
|`smoke\_test`|`False`|`True` uses a small subset and 1–2 epochs, writing to `runs/smoke/`. Use it to check that everything runs.|
|`run\_sweep`|`True`|`False` trains only the default setting for each model instead of all 5.|
|`finetune`|`True`|`False` skips stage 2 (fine-tuning ResNet `layer4`).|
|`retrain`|`False`|`True` ignores saved checkpoints and trains again.|

## References

* Xu et al., "Show, Attend and Tell: Neural Image Caption Generation with Visual Attention," ICML 2015.
* Vinyals et al., "Show and Tell: A Neural Image Caption Generator," CVPR 2015.
* He et al., "Deep Residual Learning for Image Recognition," CVPR 2016.
* Hodosh, Young and Hockenmaier, "Framing Image Description as a Ranking Task: Data, Models and Evaluation Metrics," JAIR 2013 (Flickr8k).
* Burns et al., "Women Also Snowboard: Overcoming Bias in Captioning Models," ECCV 2018.

