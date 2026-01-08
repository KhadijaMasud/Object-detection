Objectness Measure — Group B (MS + SS + CC) 
Short summary

What: Generic objectness proposal system combining Multi-scale Saliency (MS), Superpixel Straddling (SS) and Color Contrast (CC).
Goal: Produce ranked window proposals likely to contain an object (not class-specific).
Group: Group B (Even roll numbers — CC cue implemented).

Table of contents
Quick start 
Requirements & install 
Usage examples (batch + demo) 
Input / expected dataset layout 
Outputs (what each file means) 
Configurable parameters & tuning 
Training / parameter learning 
Tests & debugging tips 
Performance & notes 
GitHub push checklist & license 

1) Quick start
Install:
pip install -r requirements.txt
Single command (batch):
python main.py --input_folder "F:/cv/objectness-groupB/Dataset" --output_folder "F:/cv/objectness-groupB/results" --ext png --n_windows 300 --top_k 5

2) Requirements & install
Python 3.8+ (tested)
Packages: numpy, opencv-python, scikit-image, scipy, matplotlib, scikit-learn
Install:
pip install -r requirements.txt

3) Usage (detailed)
Batch process:
python main.py
--input_folder "path/to/images"
--output_folder "path/to/results"
--ext png
--n_windows 300
--top_k 5
--cc_expand 1.4
Quick tests:
python tests_test_ms.py
python tests_test_ss.py
python tests_test_cc.py
Training demo:
python train_demo.py

4) Input / dataset
Input folder: image files (*.jpg, *.png, *.bmp).
For parameter learning use VOC-style images with GT boxes; training scripts expect lists of (image, gt_boxes).
Tip: Provide a small training set (5–10 images) to tune thresholds.

5) Outputs (one folder per image)
For each input image <name> a folder <output>/<name>/ is created:

<name>_sal_scale_{i}.{ext} — Saliency map at scale i (bright = salient).
<name>_bin_scale_{i}.{ext} — Binary thresholded saliency maps.
<name>_ms_combined.{ext} — Combined multi-scale saliency map.
<name>_superpixels.{ext} — Superpixel boundaries overlay.
<name>_cc_heat_raw.{ext} — CC raw heatmap (per-window maxima).
<name>_cc_heat_overlay.{ext} — CC heatmap blended on the image.
<name>_proposals.{ext} — Top-K proposal boxes overlaid.
<name>_proposals.csv — Top-K proposals with columns: score, x1, y1, x2, y2, ms, ss, cc

6) Configurable parameters & where to change them
CLI:
--n_windows : number of random windows sampled (increase for better recall on small objects).
--top_k : number of proposals saved/visualized.
--cc_expand : surround expansion factor for CC cue (default 1.4).
--ext : output image format (png/jpg).

