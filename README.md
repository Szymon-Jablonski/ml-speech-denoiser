# Speech Audio Denoiser

## How to run the notebooks

1. Open the shared Google Drive folder: https://drive.google.com/drive/folders/1FogEgAKr39y7ODDGQTP3SFny2-JZ5sPK?usp=sharing
2. Right-click the folder, choose **Organize → Add shortcut** and put the shortcut in **My Drive**, named **`Denoiser`**.
3. Open a notebook in Google Colab, select *Runtime → Change runtime type → T4 GPU* and run the cells from top to bottom.

| Notebook | Open |
|---|---|
| `denoiser_cnn.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Szymon-Jablonski/ml-speech-denoiser/blob/main/denoiser_cnn.ipynb) |
| `denoiser_ont.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Szymon-Jablonski/ml-speech-denoiser/blob/main/denoiser_ont.ipynb) |

Trained models are saved on Drive under `MyDrive/Denoiser/models/`, so training continues where it stopped if Colab disconnects. To run locally instead, extract `DenoiserDataV2.tar` into the repository root.

## About the project

A university machine learning project that removes background noise from speech recordings with PyTorch. We compare a supervised approach, which learns from noisy and clean pairs, with a self-supervised one that never sees clean speech during training.

**Data:** clean Polish speech from [Common Voice](https://commonvoice.mozilla.org/) mixed with noise from [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) and synthetic white / pink / brown noise at 10, 5 and 0 dB SNR. The test set has speakers, sentences and noise recordings that appear in neither train nor validation.

**Evaluation:** SI-SDR, PESQ and STOI on the test set, plus listening.

## Approaches

### 1. Supervised CNNs (noisy → clean)

Following [1], we train small U-Nets to map a noisy recording to the clean one, with an L1 loss on the waveform plus an L1 loss on the log spectrogram. Three models of the same size differ only in their input:

- **Waveform:** a 1-D U-Net that outputs the clean waveform directly.
- **Spectrogram:** a 2-D U-Net on the STFT that predicts a mask between 0 and 1.
- **Mel spectrogram:** the same on 80 Mel bands.

The mask models reuse the phase of the noisy input.

### 2. Self-supervised Only-Noisy Training (noisy → noisy)

ONT [2] learns from single noisy recordings. Neighbouring samples of a recording are randomly split into two half-length signals, $s_1(y)$ and $s_2(y)$. The speech in both is almost the same, while white noise is independent between them. The network learns $s_1(y) \to s_2(y)$, and since it cannot predict the noise in the target, it learns to output the speech. A regularisation term keeps the output from becoming too smooth. The model is DCUNet-10 [3], a complex-valued U-Net that changes both the magnitude and the phase.

The noise is still added artificially (white noise at 0 dB SNR), but clean speech is used only for the metrics. ONT needs noise that is independent between neighbouring samples, so it should work worse on real-world noise.

## Data used by each notebook

Both notebooks use the same speech recordings from `DenoiserDataV2` (44.1 kHz, mono, 1–11 s each, about 5 s on average), but different noise:

| | `denoiser_cnn.ipynb` | `denoiser_ont.ipynb` |
|---|---|---|
| Training data | noisy + clean pairs | noisy recordings only |
| Noise | UrbanSound8K (70 %), white / pink / brown (30 %) | white noise only |
| Training SNR | 10, 5 and 0 dB | 0 dB |
| Test SNR | 10, 5 and 0 dB | −5, 0, 5 and 10 dB |
| Train / val / test recordings | 7000 / 1750 / 100 | 7000 / 200 / 100 |
| Noise mixed in by | the dataset (`noisy` files) | the notebook (clean files + own white noise) |

> [!IMPORTANT]
> **The results of the two notebooks are not directly comparable.** The CNNs are trained and tested on real-world and coloured noise, which is much harder, while ONT is trained and tested only on white noise, which suits its assumptions. The SNRs and the validation sets also differ. The test speech is the same, but the noise added to it is not.

## Repository structure

- [`generate_dataset_v2.py`](generate_dataset_v2.py): builds the `DenoiserDataV2` dataset.
- [`denoiser_cnn.ipynb`](denoiser_cnn.ipynb): the supervised U-Nets (waveform, spectrogram, Mel).
- [`denoiser_ont.ipynb`](denoiser_ont.ipynb): the self-supervised ONT denoiser.

## References

1. A. Défossez, G. Synnaeve, Y. Adi, "Real Time Speech Enhancement in the Waveform Domain," *Interspeech*, 2020. [arXiv:2006.12847](https://arxiv.org/abs/2006.12847)
2. J. Wu, Q. Li, G. Yang, L. Li, L. Senhadji, H. Shu, "Self-Supervised Speech Denoising Using Only Noisy Audio Signals," *Speech Communication*, 2023. [arXiv:2111.00242](https://arxiv.org/abs/2111.00242)
3. H.-S. Choi, J.-H. Kim, J. Huh, A. Kim, J.-W. Ha, K. Lee, "Phase-Aware Speech Enhancement with Deep Complex U-Net," *ICLR*, 2019. [arXiv:1903.03107](https://arxiv.org/abs/1903.03107)
