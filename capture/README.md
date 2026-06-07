# Capture Utility

Run this from the project root:

```powershell
.\.venv\Scripts\python capture\main.py
```

What it does:

- opens a live preview with RGB on the left and depth on the right
- enables RealSense high-accuracy mode
- requests the 1280x720 @ 30 FPS stream setup
- lets you click the `OK` button at the bottom to save the current sample
- saves paired files into `capture/frames/`

Saved files per capture:

- `sample0001_rgb.png`
- `sample0001_depth.png`
- `sample0001_depth_raw.png`
- `sample0001_depth_raw.npy`
- `sample0001_depth_preview.png`
- `sample0001_meta.json`

Notes:

- `sampleXXXX_depth.png` is saved as a CASIA-style grayscale depth image so it looks like the training-set depth JPGs.
- `sampleXXXX_depth_raw.png` and `sampleXXXX_depth_raw.npy` preserve the true RealSense metric depth values.
- `sampleXXXX_depth_preview.png` is a colorized view for human inspection. Use this to visually check depth quality.
- Press `Esc` or `Q` to quit.
