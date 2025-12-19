## Cat vs Dog Image Classifier

Lightweight PyTorch project that trains a convolutional neural network (CNN) to distinguish between cat and dog images. The repository contains everything you need to train the model on your own dataset and run predictions on new images.

### 1. Environment setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare the dataset

Use any cat/dog photo dataset (e.g. Kaggle's Dogs vs Cats). Arrange the images in folders that follow the `ImageFolder` convention:

```
data/
  train/
    cat/
      cat001.jpg
    dog/
      dog001.jpg
  val/               # optional but recommended
    cat/
    dog/
```

If you do not have a separate validation set, the training script can automatically carve out a validation split (20% by default) from the training directory.

### 3. Train the model

```bash
python train.py \
  --train-dir data/train \
  --val-dir data/val \
  --epochs 12 \
  --batch-size 32 \
  --output-dir artifacts
```

Important flags you can tweak:

- `--val-dir`: drop this flag to let the script create a validation split.
- `--image-size`: default is 224; set a different resolution if you want larger/smaller inputs.
- `--lr`, `--epochs`, `--batch-size`: standard training hyper-parameters.

Successful training saves a checkpoint (`cat_dog_model.pt`) inside the chosen `--output-dir`.

### 4. Run predictions

```bash
python predict.py \
  --checkpoint artifacts/cat_dog_model.pt \
  path/to/photo1.jpg path/to/photo2.jpg
```

The script prints the predicted label (cat/dog) and the confidence score for each image.

### 5. Tips

- Collect balanced examples so each class has roughly the same number of images.
- Keep a few photos aside as a test set that the model never sees during training.
- If you have access to a GPU, training will be significantly faster; otherwise the code automatically falls back to CPU.
