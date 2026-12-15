# Frequency-domain feature fusion for OCT denoising

Reimplements the frequency modules of THFN-OCT (Yang et al., *Biomed. Opt. Express* 16(11), 2025) and compares
three small U-Nets (A plain, B +FreqSkip, C +FreqSkip+FFT gate) against a classical frequency-domain ladder
(Gaussian/Butterworth LPF, wavelet BayesShrink, NLM, BM3D, wavelet fusion) on real Duke-2013 SD-OCT scans.
EEE F435 Digital Image Processing, BITS Pilani, 2026. Report: [2024A8PS1301P.pdf](2024A8PS1301P.pdf).

**Live demo:** https://hungrybrat--oct-freq-denoising-web.us-east.modal.run (sleeps when idle; the first load takes about 30 s)

## Run the demo locally

```bash
pip install -r requirements.txt
python demo/app.py          # http://127.0.0.1:7860
```

Tabs: frequency lab (live LPF/HPF/high-boost), method shootout (any method on a bundled scan or your upload),
inside the network (FreqSkip bands, learned FFT gate), stress test (gain/offset/noise). Runs on CPU; uses the
trained checkpoints in `outputs/` and the scans in `samples/`.
The hosted copy is deployed with `modal deploy deploy_modal.py`.

## Reproduce the results

```bash
python code/main.py --all                     # downloads Duke-2013 (455 MB) into data/, ~35 min on a GPU
python demo/run_unseen.py path/to/scan.png    # full pipeline on one new image -> demo/runs/<name>/
```

`--all` tunes the classical methods on the 2 validation scans, trains any missing checkpoint (1500 steps each),
and writes every table and figure to `outputs/`. Split (seed 0): 10 train / 2 val / 6 test, in `outputs/split.json`.

## Data

Duke-2013 SBSDI dataset, Fang et al., *IEEE TMI* 32(11), 2013, academic use with citation. See `samples/SOURCES.md`.
