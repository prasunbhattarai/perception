# Shopping list: real cloth test rig (10 Dec 2026)

**Goal.** The first real-world test of the system: a real T-shirt folded by hand.
- **Main camera:** a stereo camera (colour + depth) overhead. This is the only input the system gets.
- **Support cameras:** two cheap cameras at the sides, used **only to check** hidden points, never fed to the system.
- **Ground truth:** a white T-shirt with coded markers.
- **Hand tracking:** gloves with coloured fingertips.

**Prices** were checked on Daraz Nepal on 10 Dec 2026 and can change. "Overseas" items ship in about 1–3 weeks. Nothing has been ordered; buying is your call.

## 1. Must have

| # | Item | Daraz listing (item id) | Price (Rs) | Notes |
|---|---|---|---|---|
| 1 | **Stereo camera** GXIVISION LSM22100, **4.2 mm / 54° variant (no tripod)** | "Dual Lens Synchronous USB Camera Module … 2560x720" (291777074) | **5,314** + 100 delivery | Overseas, 20–29 Dec, 14-day free return, no warranty, seller 78% positive. Test it the day it arrives. |
| 2 | **Overhead mount**: tripod with a horizontal arm | JMARY KP-2207 Professional Tripod with Horizontal Axis (409433410; also 437375473 at Rs 3,125) | **2,790** | Bagmati, rated 5.0. Holds the camera about 1–1.2 m above the table looking straight down. Check the camera board has a 1/4" screw hole; if not, clamp or zip-tie it to a small plate. |
| 3 | **Plain white cotton T-shirt** (buy 2: one spare) | e.g. Binay Embroidery White Plain Cotton T-Shirt (117927951) | **453 × 2** | A plain, light shirt, so the markers stand out. |
| 4 | **Markers on the shirt** (see §3) | local T-shirt print shop (recommended), or ESHANG iron-on transfer paper for cotton, 5 A4 sheets (478308340) | **shop: ask (~500–1,500, estimate)**; paper **1,306** | Iron-on paper needs an **inkjet printer** and an iron. ⚠ **Sublimation paper (e.g. Rs 780) does NOT work on cotton.** |
| 5 | **Gloves** | Cotton White Safety Gloves (164734947) | **49** per pair (buy 2–3) | Fingertips coloured, see §3. |
| 6 | **Fingertip colour**: permanent fabric marker, or bright coloured tape | e.g. permanent paint markers (128911594) | **~400–520** | Two distinct bright colours (fluorescent green and magenta). |
| 7 | **USB extension cable, 5 m** | MP USB Extension Cable 5m (111231195) | **590** | The stereo camera's cable is only 1.5 m; the overhead camera needs to reach the laptop. |

**Must-have total:** about **Rs 10,500–12,000** (with the print shop or iron-on paper).

## 2. Support cameras and comfort (strongly recommended)

| # | Item | Daraz listing (item id) | Price (Rs) | Notes |
|---|---|---|---|---|
| 8 | **2 support webcams** (1080p) | "Webcam 1080P Full HD USB Web Camera" (100746642, Bagmati) or (510386540, Overseas, Rs 2,125); a known brand: Logitech C270 720p (127948905), Rs 4,900 | **1,800 × 2** | **Free alternative:** two phones as webcams with DroidCam (Android). |
| 9 | 2 small tripods for the support cameras | e.g. "Youtuber Portable Tripod Stand 3110" (10139…) or a basic metal stand | **~600 × 2** | Low, at the table sides, tilted 30–45° up toward the cloth. |
| 10 | **Even light**: LED ring light with stand | Dimmable 10 Inch LED Ring Light (103165085) | **969** | Avoid flicker and harsh shadows; no direct sunlight. |
| 11 | **Dark, non-shiny table cover** | black felt or cotton from a local cloth shop (not checked on Daraz) | **~300–500** (estimate) | Contrast against the white shirt; this makes cloth/table separation easy. |
| 12 | 4-port USB 3.0 hub (backup only) | 4-Port USB 3.0 Hub (132035824) | **425** | Prefer separate laptop ports: 3 cameras on one hub can choke the bandwidth. |
| 13 | **Calibration checkerboard**, printed A3, glued to stiff board | local print shop | **~100–200** (estimate) | I'll provide the exact pattern file. |

**Full rig total:** about **Rs 16,000–18,000**. With phones instead of webcams: about **Rs 12,500–14,500**.

## 3. Marker and glove specification (I will prepare the print files)
- **Shirt markers:**
  - ArUco codes, about 2.5 cm square, on a grid every 4–5 cm, on the **front and back with different code sets** (so we know which layer is visible);
  - about 100–150 per side;
  - small plain black dots in between, as extra texture for stereo depth.
- **Print-shop route (easiest):** give them the PDF and ask for direct-to-garment or DTF printing on both sides of a white cotton T-shirt.
- **Gloves:**
  - colour the thumb and index fingertip of the **left** glove **green** and of the **right** glove **magenta**;
  - this makes each hand and its grasp point easy to detect, and tells the two hands apart.

## 4. Layout

```
                 [stereo camera]  <- on the tripod's horizontal arm, ~1.0-1.2 m up, looking straight down
                        |
                        v
  [support cam L]   ___________   [support cam R]     <- low, at the table sides, 30-45 deg up,
   (30-45 deg up)  |  T-shirt  |   (30-45 deg up)        facing each other across the shirt
                   |___________|
                  dark table cover            ring light behind the overhead camera, pointing down
```

## 5. What I build while the parts arrive (software, about 3–4 days)
1. A capture script: stereo + 2 support cameras, timestamps, locked exposure and white balance.
2. Calibration: checkerboard → each camera's lens parameters and the positions of all 3 cameras relative to each other.
3. Stereo depth (OpenCV SGBM, free for commercial use).
4. Detection: shirt markers → 3-D ground truth (triangulated with the support cameras); glove fingertips → grasp points.
5. An adapter into the SDK, plus scoring (visible points directly; hidden points from the support cameras and at reappearance).
6. Print files: the marker sheets (front and back), the glove colours, the checkerboard, and a one-page recording guide.

## 6. Notes
- **Cheapest useful start:** items 1, 2, 3, 4, 5, 6, 7 plus two phones, about Rs 11,000.
- **Seller risk:** the stereo camera has no reviews and no warranty. Plug it in and check both lenses and the 30 fps output within the 14-day return window.
- **One caveat stays:** the models are trained on simulated T-shirts and VR hand motion, so the first real result may be worse than the simulated numbers. That is what this test is for.
