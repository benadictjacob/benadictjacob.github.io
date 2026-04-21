import base64
import io
import unittest

from PIL import Image

from image_compression_service import process_image


class ProcessImageTests(unittest.TestCase):
    def _jpeg_bytes(self, width: int, height: int, quality: int = 90) -> bytes:
        image = Image.new("RGB", (width, height), (200, 100, 50))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def test_pass_for_small_input(self):
        data = self._jpeg_bytes(40, 40, quality=70)
        result = process_image(data)
        self.assertEqual(result["status"], "pass")
        self.assertLessEqual(result["size_kb"], 50)

    def test_reject_for_large_input_bytes(self):
        # artificial non-image payload > 5MB should be rejected before decode
        payload = b"0" * (6 * 1024 * 1024)
        result = process_image(payload)
        self.assertEqual(result["status"], "reject")

    def test_base64_input(self):
        data = self._jpeg_bytes(1400, 1400, quality=95)
        encoded = base64.b64encode(data).decode("ascii")
        result = process_image(encoded)
        self.assertIn(result["status"], {"compressed", "pass"})


if __name__ == "__main__":
    unittest.main()
