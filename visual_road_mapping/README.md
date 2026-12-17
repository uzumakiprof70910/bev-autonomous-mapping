# Visual 2D road mapping from a video (no ROS 2)

Turns one forward-facing road video into:
- `road_2d_mapping.mp4` - camera view with road segmentation next to a top-down map that builds up as the vehicle moves
- `road_2d_map.png` - the final map with start, end and the travelled path
- `path.csv` - estimated time, x, z (metres) and heading (degrees) per processed frame

## Run

    pip install -r requirements.txt
    python road_mapping.py your_video.mp4 --out output/

`ffmpeg` is optional; if it is installed the video is re-encoded so it plays everywhere.

## Settings

| Option | Default | Meaning |
|---|---|---|
| `--cam-height` | 1.4 | camera height above the ground in metres |
| `--hfov` | 63 | horizontal field of view in degrees |
| `--horizon` | 0.27 | horizon row as a fraction of image height (0 = top) |

Distances scale with `--cam-height` and `--hfov`. Set them to your real camera for a better scale.

## How it works

1. Road segmentation: colour model seeded from the road in front of the camera, minus vertical structures (pillars, fences, people), inside a road-shaped region with a range limit.
2. Inverse perspective mapping projects each frame onto the ground plane.
3. Forward distance comes from aligning consecutive top-down ground images; heading comes from far-field optical flow.
4. Road and non-road labels from every frame are voted into one global grid (0.1 m cells).

## Limits

- The map is approximate: scale depends on the camera settings, and heading drifts because there is no loop closure.
- The colour-based road mask can be wrong where walls or paths look like the road.
- Tuned for a walking-speed, handheld, forward-facing camera on a grey road.
