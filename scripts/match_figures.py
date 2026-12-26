"""The match pictures in the README, from CC0 photos.     python scripts/match_figures.py <work folder>

Needs pycolmap, Pillow, the Inter font (or --font/--bold), torch, kornia, and SSBENCH_XFEAT_DIR for XFeat. About 40 minutes on 2 CPU cores, nearly all of it for the camera positions.
1. photos  download each place's photo set from Poly Haven (CC0), 2400 px
2. sfm     camera positions from the whole set with COLMAP (SIFT features)
3. pairs   one pair per place by a rule that sees no matcher (choose), lens distortion removed, 1600 px
4. match   the five methods with the settings chosen for ETH3D
5. draw    a match is correct within 3 px of the line that the camera positions predict, in both photos
"""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

PLACES = {"brick_factory_02": "Brick yard", "burnt_warehouse": "Burnt warehouse", "old_hall": "Old hall", "abandoned_bakery": "Abandoned bakery"}
METHODS = {"DASH": ("dash_upright", 8192, "adalam"), "ALIKED + LightGlue": ("aliked", 2048, "lightglue"), "XFeat + LighterGlue": ("xfeat", 4096, "lighterglue"),
           "SIFT": ("rootsift", 8192, "ratio0.8"), "ORB": ("orb", 8192, "ratio0.9")}
LIMIT = 3.0
OK, BAD = (0, 190, 255), (255, 110, 20)


def line_distance(T, K0, K1, a, b):
    """The larger of the two distances (px) between a matched point and the epipolar line of its partner."""
    t = T[:3, 3]
    X = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K1).T @ X @ T[:3, :3] @ np.linalg.inv(K0)
    h = lambda x: np.c_[x, np.ones(len(x))]
    l1, l0 = h(a) @ F.T, h(b) @ F
    e = np.abs((h(b) * l1).sum(1))
    return np.maximum(e / np.hypot(l1[:, 0], l1[:, 1]), e / np.hypot(l0[:, 0], l0[:, 1]))


def choose(pairs):
    """pairs: (overlap, name, name, shared points, ray angle, roll, roll). Of those sharing 5-30% of their points (at least 30), seen from clearly different places (4 degrees) and
    upright (20 degrees), the middle one by overlap."""
    ok = sorted(p for p in pairs if .05 <= p[0] <= .3 and p[3] >= 30 and p[4] >= 4 and max(abs(p[5]), abs(p[6])) <= 20)
    return ok[len(ok) // 2] if ok else None


def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dashcv-figures"}), timeout=120).read()


def photos(work, place):
    out = work / "im" / place
    out.mkdir(parents=True, exist_ok=True)

    def get(item):
        name, v = item
        f = out / f"{int(name):03d}.jpg" if name.isdigit() else out / f"{name}.jpg"
        if not f.exists():
            im = cv2.imdecode(np.frombuffer(fetch((v.get("jpg_plain") or v["jpg_pretty"])["url"]), np.uint8), cv2.IMREAD_COLOR)
            k = 2400 / max(im.shape[:2])
            cv2.imwrite(str(f), cv2.resize(im, (round(im.shape[1] * k), round(im.shape[0] * k)), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
    with ThreadPoolExecutor(4) as e:
        list(e.map(get, json.loads(fetch("https://api.polyhaven.com/files/" + place))["backplates"].items()))


def sfm(work, place):
    import pycolmap as pc
    out, im = work / "sfm" / place, work / "im" / place
    if not (out / "done").exists():
        out.mkdir(parents=True, exist_ok=True)
        (out / "d.db").unlink(missing_ok=True)
        pc.set_random_seed(0)
        e, r, m = pc.FeatureExtractionOptions(), pc.ImageReaderOptions(), pc.FeatureMatchingOptions()
        e.max_image_size, r.camera_model, m.guided_matching = 2400, "SIMPLE_RADIAL", True
        pc.extract_features(out / "d.db", im, camera_mode=pc.CameraMode.PER_IMAGE, reader_options=r, extraction_options=e, device=pc.Device.cpu)
        pc.match_exhaustive(out / "d.db", matching_options=m, device=pc.Device.cpu)
        pc.incremental_mapping(out / "d.db", im, out)
        (out / "done").touch()
    return max((pc.Reconstruction(str(d)) for d in out.iterdir() if d.name.isdigit()), key=lambda x: x.num_reg_images())


def candidates(R):
    I = {i.name: (i.cam_from_world().matrix(), {p.point3D_id for p in i.points2D if p.has_point3D()}) for i in R.images.values() if i.has_pose}
    ups, near = np.array([-T[1, :3] for T, _ in I.values()]), np.cos(np.radians(20))
    u = ups[ups @ ups[(ups @ ups.T > near).sum(1).argmax()] > near].mean(0)
    roll = lambda T: float(np.degrees(np.arctan2((T[:, :3] @ u)[0], -(T[:, :3] @ u)[1])))
    for a, b in combinations(sorted(I), 2):
        (A, p), (B, q) = I[a], I[b]
        if len(p & q) >= 30:
            X = np.array([R.points3D[k].xyz for k in p & q])
            v, w = X + A[:, :3].T @ A[:, 3], X + B[:, :3].T @ B[:, 3]
            c = (v * w).sum(1) / np.linalg.norm(v, axis=1) / np.linalg.norm(w, axis=1)
            yield len(p & q) / min(len(p), len(q)), a, b, len(p & q), float(np.median(np.degrees(np.arccos(np.clip(c, -1, 1))))), roll(A), roll(B)


def straighten(im, f, cx, cy, k):
    """The photo at 1600 px without lens distortion, enlarged just enough to hide black corners, and its camera matrix. COLMAP counts from the corner of the first pixel, OpenCV from its center."""
    h, w = im.shape[:2]
    W, H = (1600, round(h * 1600 / w)) if w >= h else (round(w * 1600 / h), 1600)
    g, x, y = W / w, np.linspace(0, W - 1, 20), np.linspace(0, H - 1, 20)
    edge = np.array([(i, j) for i in x for j in (0, H - 1)] + [(i, j) for j in y for i in (0, W - 1)])
    zoom = 1.0
    while True:
        r = (edge - [W / 2 - .5, H / 2 - .5]) / (f * g * zoom)
        d = r * (1 + k * (r ** 2).sum(1, keepdims=True)) * f + [cx - .5, cy - .5]
        if d.min() >= 0 and (d <= [w - 1, h - 1]).all():
            break
        zoom += .002
    K = np.array([[f * g * zoom, 0, W / 2 - .5], [0, f * g * zoom, H / 2 - .5], [0, 0, 1]])
    maps = cv2.initUndistortRectifyMap(np.array([[f, 0, cx - .5], [0, f, cy - .5], [0, 0, 1]]), np.array([k, 0, 0, 0.]), None, K, (W, H), cv2.CV_32FC1)
    return cv2.remap(cv2.GaussianBlur(im, (0, 0), .5) if g < 1 else im, *maps, cv2.INTER_LINEAR), K


def match(I):
    from ssbench.bench_xfeat import MATCH
    from ssbench.features import get_extractor
    for m, (name, k, how) in METHODS.items():
        e = get_extractor(name, k)
        yield m, *MATCH[how](*(e.extract(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)) for x in I))


def draw(title, I, M, regular, bold):
    """M: {method: (points in photo 1, points in photo 2, correct or not)}."""
    from PIL import Image, ImageDraw, ImageFont
    F = lambda s, b=0: ImageFont.truetype(bold if b else regular, s)
    W, G, B, head, top = 1480, 8, 20, 62, 150
    w = (W - 2 * B - G) // 2
    s, h = w / 1600, round(I[0].shape[0] * w / 1600)
    base = np.full((h, W - 2 * B, 3), 255, np.uint8)
    for x, o in zip(I, (0, w + G)):
        g = cv2.cvtColor(cv2.cvtColor(cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2RGB)
        base[:, o:o + w] = cv2.addWeighted(g, .62, g, 0, 8)
    C = Image.new("RGB", (W, top + len(M) * (h + head) + 14), "white")
    D = ImageDraw.Draw(C)
    D.text((B, 16), title, font=F(46, 1), fill="#1a1a1a")
    x = B
    for c, t in ((OK, "correct (within 3 px)"), (BAD, "wrong (more than 3 px off)")):
        D.line((x, 104, x + 56, 104), fill=c, width=7)
        if c == OK:
            D.ellipse((x + 20, 96, x + 36, 112), fill=c)
        else:
            D.line((x + 19, 95, x + 37, 113), fill=c, width=5)
            D.line((x + 19, 113, x + 37, 95), fill=c, width=5)
        D.text((x + 68, 84), t, font=F(33), fill="#444")
        x += 112 + D.textlength(t, font=F(33))
    for r, (m, (a, b, ok)) in enumerate(M.items()):
        L, q = base.copy(), lambda v: tuple(int(i) for i in np.round(v * 16))
        P0, P1 = (a + .5) * s, (b + .5) * s + [w + G, 0]
        order = np.random.default_rng(0).permutation(len(a))
        for j in order:
            cv2.line(L, q(P0[j]), q(P1[j]), OK if ok[j] else BAD, 2 if len(a) < 250 else 1, cv2.LINE_AA, 4)
        im = cv2.addWeighted(L, .75, base, .25, 0)
        for j in order:
            for u, v in (P0[j].astype(int).tolist(), P1[j].astype(int).tolist()):
                if ok[j]:
                    cv2.circle(im, (u, v), 3, OK, -1, cv2.LINE_AA)
                else:
                    cv2.line(im, (u - 4, v - 4), (u + 4, v + 4), BAD, 2, cv2.LINE_AA)
                    cv2.line(im, (u - 4, v + 4), (u + 4, v - 4), BAD, 2, cv2.LINE_AA)
        y = top + r * (h + head)
        D.text((B, y + 8), m, font=F(36, 1), fill="#1a1a1a")
        D.text((W - B, y + 12), f"{ok.sum()} of {len(a)} correct ({100 * ok.mean():.0f}%)", font=F(31), fill="#1a1a1a", anchor="ra")
        C.paste(Image.fromarray(im), (B, y + head - 6))
    return C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/images/matches"))
    ap.add_argument("--font", default="/usr/share/fonts/opentype/inter/Inter-Regular.otf")
    ap.add_argument("--bold", default="/usr/share/fonts/opentype/inter/Inter-SemiBold.otf")
    o, res = ap.parse_args(), {}
    o.out.mkdir(parents=True, exist_ok=True)
    for place, title in PLACES.items():
        photos(o.work, place)
        R = sfm(o.work, place)
        _, a, b, shared, *_ = pair = choose(candidates(R))
        I, K, T = [], [], []
        for n in (a, b):
            i = next(x for x in R.images.values() if x.name == n)
            im, k = straighten(cv2.imread(str(o.work / "im" / place / n)), *R.cameras[i.camera_id].params)
            im = cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 96])[1], cv2.IMREAD_COLOR)  # matched as saved photos, like every photo in this benchmark
            I.append(im), K.append(k), T.append(np.vstack([i.cam_from_world().matrix(), [0, 0, 0, 1]]))
        M = {m: (x, y, line_distance(T[1] @ np.linalg.inv(T[0]), *K, x, y) < LIMIT) for m, x, y in match(I)}
        draw(title, I, M, o.font, o.bold).save(o.out / f"{title.lower().replace(' ', '_')}.jpg", quality=88, subsampling=0, optimize=True)
        res[title] = dict(place=place, photos=[a, b], shared_points=shared, overlap=round(pair[0], 3), correct_of_all={m: [int(ok.sum()), len(ok)] for m, (_, _, ok) in M.items()})
        print(title, res[title], flush=True)
    (o.out / "counts.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
