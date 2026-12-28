# Moth or butterfly? A CNN image classifier

A convolutional network, trained from scratch with TensorFlow / Keras, that tells moths from butterflies.

> **The saved results are being redone.** While reviewing this project I found that the data preparation lost most of the images: every species numbers its photos `001.jpg`, `002.jpg`…, so merging 100 species into two folders made them overwrite each other. The training set kept only **330 images**. The code is fixed; the figures below come from the run before the fix.

## Results of the original run

| | |
|---|---|
| Images | 330 in total: 263 train, 33 validation, 34 test |
| Test accuracy | 84.38% |

Read it with care: it was measured on one batch of 32 images, so one image is worth about 3 points. It shows the pipeline works, not how good the model is.

## Method

- **Data:** [100 species of butterflies and moths](https://www.kaggle.com/datasets/gpiosenka/butterfly-images40-species) (Kaggle, CC0). Species with "moth" in their name are labelled moth (20 species), the others butterfly (80 species). Moth species without the word in their name are therefore mislabelled.
- **Preparation:** 150 × 150 pixels, normalised, with augmentation on the training images (rotation, shifts, shear, zoom, flip).
- **Model:** three convolution and pooling blocks (32, 64, 128 filters), a dense layer of 512 with dropout 0.5, a sigmoid output. 19 million parameters.
- **Training:** binary cross-entropy, Adam, 15 epochs.

## Run it

Open `Moths_vs_Butterflies.ipynb` in Google Colab with a GPU, add your own Kaggle API key when asked, and run every cell.

## Next steps

- Run again on the full dataset, and report precision and recall for each class: with 80 species against 20, accuracy alone is misleading.
- Compare with transfer learning (EfficientNet or MobileNet).

## Context

Bachelor's project (L3, 2025), Saad Dahlab University, Blida 1.
By [Mohamed Amar Selmani](https://amarselmani.github.io).
