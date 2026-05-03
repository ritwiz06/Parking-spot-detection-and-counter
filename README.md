# Parking Space Detection

A computer vision project that detects parking-space boundaries in a video feed and outlines each spot on screen. The app uses OpenCV connected-components analysis to find parking regions from a mask image, then draws those regions over each frame of a looping parking-lot video.

## What this project does

- Loads a precomputed mask that defines the parking-space layout.
- Extracts parking-space bounding boxes from the mask.
- Opens a video stream of the parking lot.
- Draws each parking-space boundary on top of every frame.
- Lets you inspect the layout visually in real time.

## Preview

Think of the flow like this:

`mask image -> bounding boxes -> video frame overlay -> live visualization`

## Requirements

- Python 3.11 recommended
- Packages listed in `requirements.txt`
- OpenCV GUI support on your machine so `cv2.imshow()` can open a window

## Project structure

```text
Parking Space Detection/
├── data/
│   ├── data/
│   │   ├── mask_crop.png
│   │   └── parking_crop_loop.mp4
│   └── model/
│       └── model.p
├── main.py
├── utils.py
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies.

```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## Run

From inside the `Parking Space Detection/` folder:

```bash
python main.py
```

### Controls

- Press `q` to close the OpenCV window and exit the program.

## How it works

1. `main.py` loads the parking mask and the video.
2. `cv2.connectedComponentsWithStats()` scans the mask and finds separate regions.
3. `utils.get_parking_spots_bboxes()` converts those regions into rectangular bounding boxes.
4. Each frame from the video is copied and every parking-space box is drawn on top of it.
5. The result is displayed in a window so you can visually inspect the parking layout.

## Notes

- The current `main.py` only draws parking-space boundaries. It does not yet classify a spot as empty or occupied on screen.
- `utils.py` includes `empty_or_not()`, which is ready for occupancy classification if you want to extend the app.
- The trained model is stored at `data/model/model.p`.

## Common issues

- If the window does not open, your Python build may be missing GUI support for OpenCV.
- If dependencies fail to install on Python 3.13, use Python 3.11 instead.
- If the app cannot find the video or mask, confirm you are running it from the `Parking Space Detection/` directory.

## Next steps

- Add occupancy labels for each parking space.
- Draw color-coded boxes for empty vs occupied spots.
- Add a small CLI or config file for switching input videos and masks.

