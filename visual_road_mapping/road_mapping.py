#!/usr/bin/env python3
"""
Visual 2D road mapping from one forward-facing video (no ROS 2, no GPU).

Pipeline
  1. Road segmentation  : colour model seeded from the road in front of the camera,
                          minus vertical structures (pillars, fences, people), plus a
                          road-shaped (fan) prior and a range limit.
  2. Ground projection  : inverse perspective mapping (IPM) to a top-down view
                          (assumes camera height, field of view and horizon row).
  3. Motion             : forward distance from ECC alignment of consecutive top-down
                          ground images; yaw from far-field optical flow.
  4. Mapping            : each frame's road / non-road labels are voted into one
                          global top-down grid using the estimated path.
  5. Output             : side-by-side video (camera + growing map) and a final map PNG.

Usage
  python road_mapping.py input.mp4 --out output/
  python road_mapping.py input.mp4 --cam-height 1.5 --hfov 65 --horizon 0.30

Accuracy: scale depends on --cam-height / --hfov, heading drifts (no loop closure),
and the colour-based road mask can be wrong near similar-coloured walls and paths.
"""
import argparse, os, shutil, subprocess, time
import cv2
import numpy as np

SW, SH = 424, 239          # processing resolution
RES = 0.1                  # metres per top-down pixel
XR = 10.0                  # half width of top-down view (m)
Z0, Z1 = 2.5, 22.5         # forward range of top-down view (m)
IW, IH = int(2 * XR / RES), int((Z1 - Z0) / RES)
STRIDE = 2                 # use every 2nd frame
ZMAX_SEG = 26.0            # farthest ground distance labelled in the camera view (m)
MAP_ROWS = (65, 196)       # top-down rows used for the map  (about 3 m to 16 m ahead)
MAP_COLS = (20, 180)       # top-down columns used for the map (about +/- 8 m)
ECC_ROWS = (85, 200)       # rows used for motion estimation (about 2.5 m to 14 m ahead)


# ----------------------------------------------------------------- camera model
class Camera:
    def __init__(self, hfov_deg, cam_height, horizon_frac):
        self.h = cam_height
        self.hyf = horizon_frac
        self.f = (SW / 2) / np.tan(np.radians(hfov_deg / 2))
        self.cx, self.cy = SW / 2, SH / 2
        self.hy = horizon_frac * SH
        self.pitch = np.arctan((self.cy - self.hy) / self.f)
        xs = (np.arange(IW) - IW / 2 + .5) * RES
        zs = Z1 - (np.arange(IH) + .5) * RES
        X, Z = np.meshgrid(xs, zs)
        c, s = np.cos(self.pitch), np.sin(self.pitch)
        Yc = cam_height * c - Z * s
        Zc = cam_height * s + Z * c
        self.mapx = (self.f * X / Zc + self.cx).astype(np.float32)
        self.mapy = (self.f * Yc / Zc + self.cy).astype(np.float32)
        # first image row (from top) that is within ZMAX_SEG metres of the camera
        self.rowcut = int(self.cy + self.f * (cam_height * c - ZMAX_SEG * s)
                          / (cam_height * s + ZMAX_SEG * c))

    def ipm(self, img, interp=cv2.INTER_LINEAR):
        return cv2.remap(img, self.mapx, self.mapy, interp,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ------------------------------------------------------------ road segmentation
def segment_road(frame, cam):
    """frame: BGR image (SH x SW). Returns uint8 mask, 1 = road."""
    H, W = frame.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)

    # colour model from the patch of road right in front of the camera
    y0, y1, x0, x1 = int(.82 * H), int(.97 * H), int(.36 * W), int(.64 * W)
    seed = lab[y0:y1, x0:x1].reshape(-1, 3)
    mu = np.median(seed, 0)
    mad = 1.4826 * np.median(np.abs(seed - mu), 0)
    sd = np.maximum(mad, np.array([8, 2.5, 2.5]))
    dab = np.sqrt((((lab[..., 1:] - mu[1:]) / sd[1:]) ** 2).sum(-1))
    dl = np.abs(lab[..., 0] - mu[0]) / (sd[0] * 3.5)
    m = ((dab < 3.0) & (dl < 2.2)).astype(np.uint8)

    # reject vertical structures: pillars, fences, trunks, people
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    ex = cv2.boxFilter(gx, -1, (11, 11))
    ey = cv2.boxFilter(gy, -1, (11, 11))
    vert = ((ex > 12) & (ex > 1.5 * ey)).astype(np.uint8)
    m &= 1 - cv2.dilate(vert, np.ones((9, 9), np.uint8))

    # nothing above the horizon or beyond ZMAX_SEG
    m[:max(int(cam.hy) + 2, cam.rowcut)] = 0

    # road-shaped fan that converges on the vanishing point
    vp = (W / 2, cam.hy - 0.03 * H)
    fan = np.zeros_like(m)
    pts = np.array([[-0.35 * W, H], [vp[0] - 0.015 * W, vp[1]],
                    [vp[0] + 0.015 * W, vp[1]], [1.35 * W, H]], np.int32)
    cv2.fillPoly(fan, [pts], 1)
    m &= fan

    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    # fill small holes (branch shadows, leaves)
    n2, l2, st2, _ = cv2.connectedComponentsWithStats((1 - m).astype(np.uint8), connectivity=4)
    ok = ((st2[:, 4] < 260) & (st2[:, 0] > 0) & (st2[:, 1] > 0)
          & (st2[:, 0] + st2[:, 2] < W) & (st2[:, 1] + st2[:, 3] < H))
    ok[0] = False
    m[ok[l2]] = 1

    # keep the connected region that contains the point in front of the camera
    n, lbl, _, _ = cv2.connectedComponentsWithStats(m)
    k = lbl[int(H * .9), int(W * .5)]
    if k == 0:
        sub = lbl[y0:y1, x0:x1]
        k = int(np.bincount(sub[sub > 0]).argmax()) if (sub > 0).any() else 0
    return (lbl == k).astype(np.uint8) if k else np.zeros_like(m)


# ------------------------------------------------------------------- pass 1
def analyse(video, cam):
    """Read frames; segment, project to top-down, estimate yaw."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit('Cannot open video: ' + video)
    band = np.zeros((SH, SW), np.uint8)
    band[int(.04 * SH):int(cam.hy) + 8, :] = 255          # far-field band for yaw
    grays, masks, small_masks, yaw = [], [], [], []
    prev, last_v, idx = None, 0.0, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % STRIDE == 0:
            im = cv2.resize(fr, (SW, SH), interpolation=cv2.INTER_AREA)
            m = segment_road(im, cam)
            g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (3, 3), 0)
            gi = cam.ipm(g)
            mi = cam.ipm(m * 255, cv2.INTER_NEAREST)
            val = cam.ipm(np.full((SH, SW), 255, np.uint8), cv2.INTER_NEAREST) > 127
            grays.append(gi)
            masks.append(((mi > 127) & val).astype(np.uint8) + 2 * (val & (mi <= 127)).astype(np.uint8))
            small_masks.append(np.packbits(m))
            # yaw: far features move sideways when the camera turns.  Fit
            # du = a + b*u (b absorbs forward-motion expansion), yaw = -a / f
            g0 = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            if prev is None:
                yaw.append(0.0)
            else:
                v = last_v
                p0 = cv2.goodFeaturesToTrack(prev, 200, 0.01, 6, mask=band)
                if p0 is not None and len(p0) > 12:
                    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, g0, p0, None, winSize=(15, 15), maxLevel=3)
                    good = st.ravel() == 1
                    du = (p1 - p0)[good, 0, 0]
                    uu = p0[good, 0, 0] - SW / 2
                    keep = np.abs(du) < 20
                    du, uu = du[keep], uu[keep]
                    if len(du) > 12:
                        A = np.vstack([np.ones_like(uu), uu]).T
                        inl = np.ones(len(du), bool)
                        for _ in range(3):
                            co = np.linalg.lstsq(A[inl], du[inl], rcond=None)[0]
                            res = np.abs(du - A @ co)
                            inl = res < max(0.4, 1.5 * np.median(res))
                        v = -co[0] / cam.f
                yaw.append(v)
                last_v = v
            prev = g0
        idx += 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return np.array(grays), np.array(masks), small_masks, np.array(yaw), fps / STRIDE


# ------------------------------------------------------------------- pass 2
def estimate_path(grays, masks, yaw):
    """Forward distance per step from ground alignment, heading from yaw."""
    n = len(grays)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    rowmask = np.zeros(grays[0].shape, np.uint8)
    rowmask[ECC_ROWS[0]:ECC_ROWS[1], :] = 1
    steps, last, fails = [0.0], 1.0, 0
    for i in range(1, n):
        P = cv2.GaussianBlur(grays[i - 1].astype(np.float32), (0, 0), 1.0)
        C = cv2.GaussianBlur(grays[i].astype(np.float32), (0, 0), 1.0)
        mk = ((masks[i - 1] == 1) & (masks[i] == 1) & (rowmask > 0)).astype(np.uint8)
        mk = cv2.erode(mk, np.ones((5, 5), np.uint8))
        w = np.eye(2, 3, dtype=np.float32)
        try:
            _, w = cv2.findTransformECC(P, C, w, cv2.MOTION_TRANSLATION, crit, mk, 5)
            if abs(w[1, 2]) > 4 or abs(w[0, 2]) > 3:
                raise cv2.error('implausible')
            last = float(w[1, 2])
        except cv2.error:
            fails += 1
        steps.append(max(last, 0.0))
    k = 9
    ty = np.convolve(np.pad(steps, (k // 2, k // 2), mode='edge'), np.ones(k) / k, 'valid')
    x = z = phi = 0.0
    poses = [(0.0, 0.0, 0.0)]
    for i in range(1, n):
        phi += yaw[i]
        d = ty[i] * RES
        x += d * np.sin(phi)          # no sideways slip: the camera moves along its heading
        z += d * np.cos(phi)
        poses.append((x, z, phi))
    print('  motion estimation failures: %d of %d (previous motion reused)' % (fails, n))
    return np.array(poses)


# ------------------------------------------------------------------- pass 3
def render(video, poses, small_masks, fps, out_dir):
    n = len(poses)
    xs, zs = poses[:, 0], poses[:, 1]
    XMIN, XMAX = xs.min() - XR - 4, xs.max() + XR + 4
    ZMIN, ZMAX = zs.min() - 6, zs.max() + Z1 + 4
    MW, MH = int((XMAX - XMIN) / RES), int((ZMAX - ZMIN) / RES)
    RV = np.zeros((MH, MW), np.uint16)
    OV = np.zeros((MH, MW), np.uint16)
    valid = np.zeros((IH, IW), np.uint8)
    valid[MAP_ROWS[0]:MAP_ROWS[1], MAP_COLS[0]:MAP_COLS[1]] = 1
    grays_masks = np.load(os.path.join(out_dir, '_masks.npy'))

    def affine(x, z, phi):
        c, s = np.cos(phi), np.sin(phi)
        b1 = (x - XMIN) / RES + (0.5 - IW / 2) * c + (Z1 / RES - 0.5) * s
        b2 = (ZMAX - z) / RES + (0.5 - IW / 2) * s - (Z1 / RES) * c + 0.5 * c
        return np.array([[c, -s, b1], [s, c, b2]], np.float32)

    def to_px(x, z):
        return int((x - XMIN) / RES), int((ZMAX - z) / RES)

    BG = np.array((30, 33, 31), np.uint8)
    ROAD = np.array((120, 200, 80), np.uint8)       # BGR green
    OFF = np.array((92, 140, 176), np.uint8)        # BGR brown

    def map_image():
        im = np.empty((MH, MW, 3), np.uint8)
        im[:] = BG
        im[OV > 0] = (0.55 * BG + 0.45 * OFF).astype(np.uint8)
        im[(RV > 0) & (RV >= OV)] = ROAD
        return im

    PW = 360
    raw = os.path.join(out_dir, '_raw.mp4')
    vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*'mp4v'), fps, (640 + PW, 360))
    cap = cv2.VideoCapture(video)
    idx = k = 0
    trail = []
    while True:
        ok, fr = cap.read()
        if not ok or k >= n:
            break
        if idx % STRIDE == 0:
            x, z, phi = poses[k]
            M = affine(x, z, phi)
            m = grays_masks[k]
            RV += cv2.warpAffine(((m == 1) & (valid > 0)).astype(np.uint8), M, (MW, MH), flags=cv2.INTER_NEAREST)
            OV += cv2.warpAffine(((m == 2) & (valid > 0)).astype(np.uint8), M, (MW, MH), flags=cv2.INTER_NEAREST)
            trail.append(to_px(x, z))

            im = cv2.resize(fr, (SW, SH), interpolation=cv2.INTER_AREA)
            road = np.unpackbits(small_masks[k])[:SH * SW].reshape(SH, SW) > 0
            im[road] = (0.5 * im[road] + 0.5 * ROAD).astype(np.uint8)
            left = cv2.resize(im, (640, 360))
            cv2.putText(left, 'Camera + road segmentation', (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)

            full = map_image()
            px, py = to_px(x, z)
            cx0 = int(np.clip(px - PW // 2, 0, MW - PW))
            cy0 = int(np.clip(py - int(PW * 0.62), 0, MH - PW))
            crop = full[cy0:cy0 + PW, cx0:cx0 + PW].copy()
            pts = np.array([(a - cx0, b - cy0) for a, b in trail], np.int32)
            if len(pts) > 1:
                cv2.polylines(crop, [pts], False, (255, 200, 90), 2, cv2.LINE_AA)
            vx, vy = px - cx0, py - cy0
            fw = np.array([np.sin(phi), -np.cos(phi)])
            rt = np.array([np.cos(phi), np.sin(phi)])
            tri = np.array([(vx, vy) + fw * 9, (vx, vy) - fw * 5 - rt * 5, (vx, vy) - fw * 5 + rt * 5]).astype(np.int32)
            cv2.fillPoly(crop, [tri], (255, 120, 30))
            cv2.polylines(crop, [tri], True, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.line(crop, (16, PW - 18), (16 + int(10 / RES), PW - 18), (255, 255, 255), 2)
            cv2.putText(crop, '10 m', (16, PW - 26), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(crop, '2D map (approximate)', (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(crop, '%.0fs  heading %+.0f deg' % (k / fps, np.degrees(phi)), (12, PW - 44),
                        cv2.FONT_HERSHEY_SIMPLEX, .45, (230, 230, 230), 1, cv2.LINE_AA)
            vw.write(np.hstack([left, crop]))
            k += 1
        idx += 1
    vw.release()
    cap.release()

    out_mp4 = os.path.join(out_dir, 'road_2d_mapping.mp4')
    if shutil.which('ffmpeg'):      # re-encode so it plays everywhere
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', raw, '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-crf', '24', '-movflags', '+faststart', out_mp4], check=True)
        os.remove(raw)
    else:
        os.replace(raw, out_mp4)

    full = map_image()
    ys, xs_ = np.where((RV > 0) | (OV > 0))
    y0, y1 = max(0, ys.min() - 30), min(MH, ys.max() + 30)
    x0, x1 = max(0, xs_.min() - 30), min(MW, xs_.max() + 30)
    fm = full[y0:y1, x0:x1].copy()
    pts = np.array([(a - x0, b - y0) for a, b in trail], np.int32)
    cv2.polylines(fm, [pts], False, (255, 200, 90), 2, cv2.LINE_AA)
    cv2.circle(fm, tuple(pts[0]), 6, (255, 255, 255), -1)
    cv2.circle(fm, tuple(pts[-1]), 6, (255, 120, 30), -1)
    cv2.putText(fm, 'Start', (pts[0][0] + 10, pts[0][1] + 4), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(fm, 'End', (pts[-1][0] + 10, pts[-1][1] + 4), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(fm, (20, fm.shape[0] - 24), (120, fm.shape[0] - 24), (255, 255, 255), 2)
    cv2.putText(fm, '10 m', (20, fm.shape[0] - 32), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(fm, 'Approximate map: scale and turn angle are estimates', (12, 22),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(out_dir, 'road_2d_map.png'), fm)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Visual 2D road mapping from a forward-facing video.')
    ap.add_argument('video')
    ap.add_argument('--out', default='output')
    ap.add_argument('--hfov', type=float, default=63.0, help='horizontal field of view in degrees')
    ap.add_argument('--cam-height', type=float, default=1.4, help='camera height above ground in metres')
    ap.add_argument('--horizon', type=float, default=0.27, help='horizon row as a fraction of image height')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cam = Camera(a.hfov, a.cam_height, a.horizon)
    t0 = time.time()
    print('1/3 segmenting, projecting, estimating yaw ...')
    grays, masks, small_masks, yaw, fps = analyse(a.video, cam)
    np.save(os.path.join(a.out, '_masks.npy'), masks)
    print('2/3 estimating path ...')
    poses = estimate_path(grays, masks, yaw)
    np.savetxt(os.path.join(a.out, 'path.csv'), np.c_[np.arange(len(poses)) / fps, poses[:, 0], poses[:, 1], np.degrees(poses[:, 2])],
               delimiter=',', header='time_s,x_m,z_m,heading_deg', comments='', fmt='%.3f')
    print('  distance %.0f m, final heading %.0f deg' % (np.hypot(np.diff(poses[:, 0]), np.diff(poses[:, 1])).sum(), np.degrees(poses[-1, 2])))
    print('3/3 rendering video and map ...')
    render(a.video, poses, small_masks, fps, a.out)
    os.remove(os.path.join(a.out, '_masks.npy'))
    print('done in %.0f s -> %s' % (time.time() - t0, a.out))


if __name__ == '__main__':
    main()
