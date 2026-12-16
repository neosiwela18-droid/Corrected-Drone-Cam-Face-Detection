# Drone Cam Face Detection

A facial recognition script that streams from a drone camera, compares detected faces against a reference image using ArcFace embeddings, and saves matches to disk.

## Features

- Extracts a face embedding from a reference image (`training_image.jpg`) using DeepFace with the ArcFace model and RetinaFace detector.
- Maintains a UDP heartbeat to the drone at `192.168.1.1:7099` so the video stream stays alive.
- Captures frames via OpenCV and checks them against the reference vector once per second using cosine distance.
- Flags a match when cosine distance is at or below `0.68` and saves matching frames to a timestamped folder.
- Deletes the output folder automatically if no matches were found.
- Runs for a maximum of 20 frames or until `q` is pressed.

## Requirements

- Python 3
- `deepface`
- `opencv-python` (`cv2`)
- `numpy`

Install with:

```bash
pip install deepface opencv-python numpy
```

## Usage

1. Place a reference photo named `training_image.jpg` in the working directory.
2. Set `DRONE_IP` and `STREAM_URL` to match your drone's RTSP feed. Note that `cap = cv.VideoCapture(0)` currently reads from the local webcam, not the drone stream.
3. Run the script:

```bash
python code.py
```

4. Press `q` in the preview window to quit early.

## How It Works

1. **Reference embedding** — loads `training_image.jpg`, computes a 512-dimensional ArcFace embedding, prints confidence and vector stats, then saves it to `vec_a.npy`.
2. **Heartbeat thread** — a daemon thread sends a 2-byte UDP payload every second to keep the drone link active.
3. **Capture loop** — reads frames, processes one per second, detects faces with RetinaFace, and compares embeddings via cosine similarity.
4. **Output** — matching frames are written to `choose_a_folder_every_run_will_have_a_folder_thats_unique_<timestamp>/`.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DRONE_IP` | `192.168.1.1` | Drone address for heartbeat |
| `HEARTBEAT_PORT` | `7099` | UDP heartbeat port |
| `STREAM_URL` | `rtsp://192.168.1.1:7070/webcam` | Drone stream URL (declared but unused) |
| `THRESHOLD` | `0.68` | Max cosine distance for a match |
| `interval` | `1.0` | Seconds between processed frames |

## Notes

- Frames without a detectable face raise `FaceNotDetected` and are skipped.
- The reference vector is saved as `vec_a.npy` and reloaded at inference time.
