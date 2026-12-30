import unittest

import numpy as np
from PIL import Image

from food_agent.image_ops import box_iou, expand_box
from food_agent.views import REGIONS, View, region_box

MARK = (300, 120, 360, 150)      # x1, y1, x2, y2 of a red patch in the original photo


def photo():
    arr = np.zeros((400, 600, 3), dtype=np.uint8)     # 600 wide, 400 high
    arr[MARK[1]:MARK[3], MARK[0]:MARK[2]] = (255, 0, 0)
    return Image.fromarray(arr)


def find_mark(image):
    arr = np.asarray(image.convert("RGB")).astype(int)
    ys, xs = np.nonzero((arr[..., 0] > 200) & (arr[..., 1] < 60) & (arr[..., 2] < 60))
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


class MapBack(unittest.TestCase):
    def check(self, view, tol=3):
        mapped = view.to_original(find_mark(view.image))
        for got, want in zip(mapped, MARK):
            self.assertLessEqual(abs(got - want), tol, f"{mapped} vs {MARK}")

    def test_identity(self):
        self.check(View(photo()))

    def test_crop(self):
        self.check(View(photo()).crop((250, 80, 420, 200), margin=0.0))

    def test_each_rotation(self):
        for deg in (90, 180, 270):
            with self.subTest(deg=deg):
                v = View(photo()).rotate(deg)
                self.assertEqual(v.size, (400, 600) if deg != 180 else (600, 400))
                self.check(v)

    def test_chain(self):
        v = View(photo()).crop((200, 50, 500, 300), margin=0.0).rotate(90).enhance("upscale")
        v = v.crop(find_mark(v.image), margin=0.5).rotate(270)
        self.check(v, tol=4)

    def test_enhance_without_resize_keeps_mapping(self):
        v = View(photo()).crop((250, 80, 420, 200), margin=0.0).enhance("sharpen")
        self.check(v)

    def test_extent(self):
        v = View(photo()).crop((100, 100, 200, 200), margin=0.0)
        self.assertEqual(v.extent_in_original(), (100, 100, 200, 200))


class Boxes(unittest.TestCase):
    def test_expand_matches_training_crop_recipe(self):
        # 1.0 x the longer side on every side, clipped to the image.
        self.assertEqual(expand_box((300, 300, 500, 340), 1000, 1000, 1.0), (100, 100, 700, 540))
        self.assertEqual(expand_box((10, 10, 110, 30), 1000, 1000, 1.0), (0, 0, 210, 130))

    def test_regions_cover_the_view(self):
        v = View(photo())
        cover = np.zeros((400, 600), dtype=bool)
        for name in REGIONS:
            x1, y1, x2, y2 = region_box(v, name)
            cover[y1:y2, x1:x2] = True
        self.assertTrue(cover.all())

    def test_iou(self):
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertEqual(box_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)


if __name__ == "__main__":
    unittest.main()
