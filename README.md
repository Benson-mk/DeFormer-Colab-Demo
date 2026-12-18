# DeFormer Colab Demo

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Benson-mk/DeFormer-Colab-Demo/blob/main/DeFormer.ipynb)

Separate a song into 12 stereo tracks with [DeFormer-M](https://github.com/facebookresearch/DeFormer#model-checkpoints). Listen to individual instruments in the notebook and download all 12 WAV files in one ZIP.

The notebook uses [`deformer_m.pt`](https://huggingface.co/facebook/DeFormer/blob/5e8783ca563f997dc697bc10c0241a1e42d63ee7/deformer_m.pt), the 152.5 million parameter model from [Meta’s inference examples](https://huggingface.co/facebook/DeFormer). It achieved the highest average separation score among the four v1.0.0 checkpoints on both [published benchmarks](https://github.com/facebookresearch/DeFormer#performance).

## Try it

1. [Open the notebook in Google Colab](https://colab.research.google.com/github/Benson-mk/DeFormer-Colab-Demo/blob/main/DeFormer.ipynb) and choose **Runtime → Run all**. Confirm **Run anyway** if prompted.
2. The notebook requests a T4 GPU, installs DeFormer, downloads the 610 MB checkpoint and separates a four-second [example mix](https://facebookresearch.github.io/DeFormer/). Step 1 displays the GPU name, checkpoint and parameter count.
3. Listen to the vocal in step 4. Switch to `ac_guitar` and rerun that cell to hear the accompaniment.
4. Click **Download ZIP** in step 5. The **download** option is on by default. Keep Colab connected until your browser finishes downloading. The link expires after 30 minutes. Rerun step 5 to get a new link.

If Colab connects to a CPU, choose **Runtime → Change runtime type → T4 GPU**, save and run all again. GPU availability depends on your Colab quota.

## Use your own audio

Choose a source in step 2 before **Run all**, or rerun step 2 and the following cells in an existing session.

- **YouTube** takes a public video link and downloads the best available mono or stereo audio stream, usually Opus or AAC. It skips tracks marked DRC or Stable volume to avoid loudness equalization. If YouTube blocks the request or only offers leveled audio, use **Upload** or **Link**.
- **Link** lets Colab download directly from a file host. Copy the download button’s HTTPS link and paste it at the masked prompt. The link must return the audio file without a login or confirmation page. You can reuse it across runtimes until it expires.
- **Upload** opens a file picker for a local recording.

For example, upload a file you can share to [tmpfiles.org](https://tmpfiles.org/). Open the resulting page, right-click **Download** and choose **Copy Link Address**. Paste that link into Colab. Anyone with a working link can download the file, so use a short expiry for temporary transfers.

Use a mono or stereo WAV, FLAC or MP3. Previews play up to ten seconds. The ZIP contains full-length 32-bit floating-point WAVs at the input sample rate.

## What to expect

The sample has vocals, acoustic guitar, bass and drums. DeFormer also produces piano, electric guitar, wind, pitched percussion, keys, sitar, effects and strings. Stems for instruments absent from the mix can contain faint traces of other sounds.

The notebook pins the source and checkpoint revisions. To fit smaller runtimes, it batches independent attention rows and decodes each stem separately after the model analyzes all 12 together. The T4 uses FP16 mixed precision. GPUs with native BF16 use Meta’s default precision.

On a T4, step 1 prepares Triton kernels for query/key normalization, rotary embeddings and FP16 LayerNorm output. It uses `torch.compile` for attention and the FP32 residual updates in the attention blocks. The MLP runs without compilation to preserve the sample values measured with Triton. Compilation adds startup time, especially on a fresh runtime. If compilation fails during setup, the notebook retries with Triton alone. If Triton setup also fails, it uses standard PyTorch operations.

Step 3 shows a progress bar for separation and estimates the remaining time after the first window. The final speed excludes setup, transfer and WAV export. A speed of 1× means a four-minute track takes four minutes to separate. DeFormer processes four-second windows with 50% overlap, so each additional window advances the track by two seconds.

In four warm runs on a Colab T4, a six-second clip made from the example took a median of 31.28 seconds across two windows (0.192×). At 15.64 seconds per window, a long track would run at about 0.128× real time. The four-second example fits in one window and gives a higher speed reading.

## Credits and license

Or Tal and Yossi Adi created [DeFormer](https://github.com/facebookresearch/DeFormer).

This notebook, the [upstream code](https://github.com/facebookresearch/DeFormer/blob/main/LICENSE), and the [model weights](https://huggingface.co/facebook/DeFormer) are licensed for **noncommercial use only** under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). When sharing, credit the creators and note any changes.
