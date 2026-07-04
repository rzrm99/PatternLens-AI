# PatternLens AI

Teach your computer a visual pattern, then find that pattern in other images. PatternLens AI is a friendly PyQt desktop application powered by OpenCV local-feature matching—no cloud account, GPU, or pre-trained dataset required.

## Features

- Draw a box around a pattern in any training image
- Learn from multiple examples for better robustness
- Detect scaled, rotated, and perspective-shifted instances
- Adjustable confidence threshold
- Scan an entire folder and export annotated matches plus CSV results
- Save and reopen reusable `.patternlens` projects
- Drag-and-drop image support
- Fully local processing

## Quick start

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## How to use

1. Click **Open training image**.
2. Drag a rectangle tightly around the pattern. Choose a textured region with corners or lettering.
3. Click **Add selected pattern**. Add examples from different angles or lighting for stronger results.
4. Click **Open target image**, followed by **Detect pattern**.
5. Export the annotated image, or use **Scan image folder** for batch processing.

## How it works

PatternLens extracts ORB keypoints and binary descriptors from each example. During detection it matches those descriptors against a target image, filters ambiguous matches with Lowe's ratio test, and estimates a RANSAC homography. Geometrically consistent matches become a perspective-aware detection polygon.

This technique works especially well for logos, labels, printed components, product packaging, circuit-board regions, artwork, and textured manufactured parts. Smooth blobs with little texture are better handled by contour/color segmentation, which is a natural future mode for this project.

## Testing

```bash
pip install pytest
pytest -q
```

## Privacy

Images never leave your computer. Project folders contain only your cropped training examples and a small JSON metadata file.

## License

MIT

