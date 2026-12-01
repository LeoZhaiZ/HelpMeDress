import unittest
from io import BytesIO

from PIL import Image

from frontend.garment_crop import crop_attachment, crop_photo, open_photo


class GarmentCropTests(unittest.TestCase):
    def test_preview_bounds_select_full_resolution_pixels(self):
        photo = Image.new("RGB", (1200, 800), "blue")
        photo.paste("red", (300, 200, 900, 600))

        crop = crop_photo(photo, [0.25, 0.25, 0.75, 0.75])
        filename, data, media_type = crop_attachment(crop, "outfit.jpg")

        self.assertEqual(filename, "outfit-crop.png")
        self.assertEqual(media_type, "image/png")
        with Image.open(BytesIO(data)) as selected:
            self.assertEqual(selected.size, (600, 400))
            self.assertEqual(selected.getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(selected.getpixel((599, 399)), (255, 0, 0))

    def test_invalid_or_empty_selections_do_not_create_a_crop(self):
        photo = Image.new("RGB", (100, 80))
        for bounds in (None, [0, 0, 0, 1], [-0.1, 0, 1, 1],
                       [0, 0, float("nan"), 1], [False, 0, 1, 1]):
            with self.subTest(bounds=bounds):
                self.assertIsNone(crop_photo(photo, bounds))

    def test_crop_coordinates_follow_the_display_orientation(self):
        photo = Image.new("RGB", (120, 80))
        exif = photo.getexif()
        exif[274] = 6
        stream = BytesIO()
        photo.save(stream, format="JPEG", exif=exif)

        oriented = open_photo(stream.getvalue())

        self.assertEqual(oriented.size, (80, 120))
        self.assertEqual(crop_photo(oriented, [0, 0, 1, 0.5]).size, (80, 60))
