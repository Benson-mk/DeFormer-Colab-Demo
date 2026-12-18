# DeFormer Colab Demo

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Benson-mk/DeFormer-Colab-Demo/blob/main/DeFormer.ipynb)

Separate a song into 12 stereo tracks with [DeFormer-M](https://github.com/facebookresearch/DeFormer#model-checkpoints). Listen to individual instruments in the notebook and download all 12 WAV files in one ZIP.

The notebook uses [`deformer_m.pt`](https://huggingface.co/facebook/DeFormer/blob/5e8783ca563f997dc697bc10c0241a1e42d63ee7/deformer_m.pt), the 152.5 million parameter model from [Meta’s inference examples](https://huggingface.co/facebook/DeFormer). It achieved the highest average separation score among the four v1.0.0 checkpoints on both [published benchmarks](https://github.com/facebookresearch/DeFormer#performance).

## Try it

1. [Open the notebook in Google Colab](https://colab.research.google.com/github/Benson-mk/DeFormer-Colab-Demo/blob/main/DeFormer.ipynb) and choose **Runtime → Run all**. Confirm **Run anyway** if prompted.
2. The notebook requests a T4 GPU, installs DeFormer, downloads the 610 MB checkpoint and separates a four-second [example mix](https://facebookresearch.github.io/DeFormer/). Step 1 displays the GPU name, checkpoint and parameter count.
3. Listen to the vocal in step 4. Switch to `ac_guitar` and rerun that cell to hear the accompaniment.
4. Tick **download** in step 5 and run it to save the ZIP before the runtime disconnects.

If Colab connects to a CPU, choose **Runtime → Change runtime type → T4 GPU**, save and run all again. GPU availability depends on your Colab quota.

For your own audio, select **Upload** in step 2 and run that cell and the ones below it. Start with a short mono or stereo WAV, FLAC or MP3. Longer tracks take more time and memory. Previews play up to ten seconds. The ZIP contains full-length 32-bit floating-point WAVs at the input sample rate.

## What to expect

The sample has vocals, acoustic guitar, bass and drums. DeFormer also produces piano, electric guitar, wind, pitched percussion, keys, sitar, effects and strings. Stems for instruments absent from the mix can contain faint traces of other sounds.

The notebook pins the source and checkpoint revisions. To fit smaller runtimes, it batches independent attention rows and decodes each stem separately after the model analyzes all 12 together. GPUs without native BF16 support use full precision.

## Credits

Or Tal and Yossi Adi created [DeFormer](https://github.com/facebookresearch/DeFormer). The [upstream code](https://github.com/facebookresearch/DeFormer/blob/main/LICENSE) and [model weights](https://huggingface.co/facebook/DeFormer) are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
