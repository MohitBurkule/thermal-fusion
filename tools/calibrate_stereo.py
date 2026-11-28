#!/usr/bin/env python3
"""Stereo calibration of the phone camera + USB thermal camera (like a stereo rig).

Input : a folder of pairs exported by the app ("Export pairs"): NNNN_rgb.jpg + NNNN_thermal.tfr,
        showing a *heated* printed checkerboard (see make_target.py) in 15–25 different poses.
Output: calibration.json — intrinsics of both cameras, distortion, and the rigid transform R,T
        (thermal → phone camera), plus reprojection errors. Copy it to the phone at
        Documents/ThermalFusion/calibration.json and the app switches to the exact stereo model.

    python calibrate_stereo.py PAIRS_DIR --cols 9 --rows 6 --square 25 [--out calibration.json] [--preview out.jpg]

--cols/--rows = INNER corners of the board, --square = square size in millimetres.
"""
import argparse, glob, json, os, sys
import cv2, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_tfr import read_tfr  # noqa: E402

UP = 4  # thermal upscale factor for corner detection


def thermal_image(path):
    meta, ts, c = read_tfr(path)
    t = c[0]
    a = meta.get('alignment', {})
    if not meta.get('oriented', False):        # pairs are saved in native sensor orientation
        t = np.rot90(t, -int(a.get('quarterTurns', 0)))
        if a.get('mirror'): t = t[:, ::-1]
    return np.ascontiguousarray(t), meta


def find_board(gray, pattern, invert_try=True):
    """Robust checkerboard detection; tries the image and its inverse (heated ink can be hot or cold)."""
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    for img in ([gray, 255 - gray] if invert_try else [gray]):
        ok, corners = cv2.findChessboardCornersSB(img, pattern, flags)
        if ok:
            return corners
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pairs'); ap.add_argument('--cols', type=int, default=9); ap.add_argument('--rows', type=int, default=6)
    ap.add_argument('--square', type=float, default=25.0, help='square size, mm')
    ap.add_argument('--out', default='calibration.json'); ap.add_argument('--preview', default=None)
    ap.add_argument('--rgb-width', type=int, default=1536, help='photo working width for detection')
    args = ap.parse_args()
    pattern = (args.cols, args.rows)
    obj = np.zeros((args.cols * args.rows, 3), np.float32)
    obj[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * (args.square / 1000.0)   # metres

    O, IT, IR, names = [], [], [], []
    t_size = r_size = None
    for tf in sorted(glob.glob(os.path.join(args.pairs, '*_thermal.tfr'))):
        n = os.path.basename(tf)[:-len('_thermal.tfr')]
        rgb = cv2.imread(os.path.join(args.pairs, n + '_rgb.jpg'))   # imread applies EXIF → upright, as in the app
        if rgb is None: continue
        t, meta = thermal_image(tf)
        # thermal: normalise, upscale, detect, scale corners back to native pixels
        t8 = cv2.normalize(t, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        t8 = cv2.resize(t8, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
        ct = find_board(t8, pattern)
        s = args.rgb_width / rgb.shape[1]
        g = cv2.cvtColor(cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        cr = find_board(g, pattern, invert_try=False)
        status = f"thermal {'ok' if ct is not None else '--'}  rgb {'ok' if cr is not None else '--'}"
        print(f'{n}: {status}')
        if ct is None or cr is None: continue
        ct = (ct.reshape(-1, 2) + 0.5) / UP - 0.5
        cr = (cr.reshape(-1, 2) + 0.5) / s - 0.5
        # both detectors may start the corner order from opposite ends; make them consistent
        if np.dot(ct[-1] - ct[0], [1, 1]) * np.dot(cr[-1] - cr[0], [1, 1]) < 0: ct = ct[::-1].copy()
        O.append(obj); IT.append(ct.astype(np.float32)); IR.append(cr.astype(np.float32)); names.append(n)
        t_size = (t.shape[1], t.shape[0]); r_size = (rgb.shape[1], rgb.shape[0])

    if len(O) < 6:
        sys.exit(f'Only {len(O)} pairs with the board found in BOTH cameras; need ≥ 6 (15–25 recommended).')

    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
    rms_t, Kt, Dt, _, _ = cv2.calibrateCamera(O, IT, t_size, None, None, flags=cv2.CALIB_FIX_K3, criteria=crit)
    rms_r, Kr, Dr, _, _ = cv2.calibrateCamera(O, IR, r_size, None, None, flags=cv2.CALIB_FIX_K3, criteria=crit)
    rms_s, Kt, Dt, Kr, Dr, R, T, E, F = cv2.stereoCalibrate(
        O, IT, IR, Kt, Dt, Kr, Dr, t_size, flags=cv2.CALIB_FIX_INTRINSIC, criteria=crit)
    # per-view stereo error, to spot bad captures
    per = []
    for o, it, ir in zip(O, IT, IR):
        ok, rv, tv = cv2.solvePnP(o, it, Kt, Dt)
        Rt, _ = cv2.Rodrigues(rv)
        pr, _ = cv2.projectPoints((R @ (Rt @ o.T + tv) + T).T, np.zeros(3), np.zeros(3), Kr, Dr)
        per.append(float(np.sqrt(((pr.reshape(-1, 2) - ir) ** 2).sum(1).mean())))

    base = float(np.linalg.norm(T)) * 1000
    angle = float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))
    cal = dict(
        version=1, model='pinhole+k1k2p1p2 (OpenCV)', pairs_used=len(O), board=dict(cols=args.cols, rows=args.rows, square_mm=args.square),
        thermal=dict(size=list(t_size), K=Kt.tolist(), dist=Dt.ravel().tolist(), rms_px=rms_t),
        rgb=dict(size=list(r_size), K=Kr.tolist(), dist=Dr.ravel().tolist(), rms_px=rms_r,
                 K_normalized=[[Kr[0, 0] / r_size[0], 0, Kr[0, 2] / r_size[0]], [0, Kr[1, 1] / r_size[1], Kr[1, 2] / r_size[1]], [0, 0, 1]]),
        R=R.tolist(), T_m=T.ravel().tolist(), stereo_rms_px=rms_s, baseline_mm=base, rotation_deg=angle,
        per_view_error_px=dict(zip(names, per)),
        fov_deg=dict(thermal_h=float(2 * np.degrees(np.arctan(t_size[0] / 2 / Kt[0, 0]))),
                     rgb_h=float(2 * np.degrees(np.arctan(r_size[0] / 2 / Kr[0, 0])))),
    )
    _, meta0 = thermal_image(sorted(glob.glob(os.path.join(args.pairs, '*_thermal.tfr')))[0])
    a = meta0.get('alignment', {})
    cal['thermal']['orientation'] = dict(quarterTurns=int(a.get('quarterTurns', 0)), mirror=bool(a.get('mirror', False)),
                                         note='K/dist describe the thermal image after this rotation/mirror (as displayed)')
    json.dump(cal, open(args.out, 'w'), indent=1)
    print(f'\nUsed {len(O)} pairs.  RMS reprojection: thermal {rms_t:.2f} px, phone {rms_r:.2f} px, stereo {rms_s:.2f} px')
    print(f'Baseline {base:.1f} mm, relative rotation {angle:.2f}°, thermal HFOV {cal["fov_deg"]["thermal_h"]:.1f}°, phone HFOV {cal["fov_deg"]["rgb_h"]:.1f}°')
    worst = sorted(per)[-3:]
    print('Worst views (px):', {k: round(v, 2) for k, v in zip(names, per) if v in worst}, '→ retake these if > 3x the median')
    print('Wrote', args.out)

    if args.preview:   # overlay using the plane at the board's distance for the first used pair
        n = names[0]; rgb = cv2.imread(os.path.join(args.pairs, n + '_rgb.jpg')); t, _ = thermal_image(os.path.join(args.pairs, n + '_thermal.tfr'))
        ok, rv, tv = cv2.solvePnP(O[0], IT[0], Kt, Dt); Z = float(tv.ravel()[2])
        H = Kr @ (R + T.reshape(3, 1) @ np.array([[0, 0, 1.0]]) / Z) @ np.linalg.inv(Kt)
        tu = cv2.undistort(t.astype(np.float32), Kt, Dt)
        v = cv2.applyColorMap(cv2.normalize(tu, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_INFERNO)
        rgbu = cv2.undistort(rgb, Kr, Dr)
        w = cv2.warpPerspective(v, H, (rgb.shape[1], rgb.shape[0])); m = cv2.warpPerspective(np.ones(t.shape, np.uint8), H, (rgb.shape[1], rgb.shape[0]))[..., None]
        cv2.imwrite(args.preview, np.where(m > 0, (0.55 * w + 0.45 * rgbu).astype(np.uint8), rgbu))
        print(f'Preview at board distance {Z:.2f} m →', args.preview)


if __name__ == '__main__':
    main()
