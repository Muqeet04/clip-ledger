import io
import json
import unittest
import zipfile

from streamlit.testing.v1 import AppTest

from quality import ROOT, groups, manifest, package, read, review


class Checks(unittest.TestCase):
    def test_groups(self):
        g = groups()
        self.assertEqual((len(g), g.sha.nunique(), g.extra_copy.sum()), (568, 221, 347))
        self.assertEqual(len(read("screen").query("duration_ms==0")), 2268)
        self.assertEqual(len(read("similarity")), 1939)

    def test_sample(self):
        m = manifest()
        self.assertEqual(len(m), 53)
        self.assertEqual(m.video_ready.sum(), 49)
        self.assertTrue(m.decoded.all())
        self.assertEqual(m[m.video_ready].split_group.nunique(), 48)
        self.assertEqual(m["flags"].str.contains("Dimensions").sum(), 30)
        self.assertEqual(m.decision.eq("Possible translation").sum(), 6)
        self.assertEqual(review(0.95).decision.eq("Possible translation").sum(), 2)
        self.assertEqual(set(m.video_id), set(read("sample").video_id))

    def test_package(self):
        with zipfile.ZipFile(io.BytesIO(package())) as z:
            self.assertIsNone(z.testzip())
            rows = list(map(json.loads, z.read("manifest.jsonl").splitlines()))
            self.assertEqual(len(rows), 53)
            self.assertTrue(
                all(r["file_name"].endswith(r["video_id"] + ".mp4") for r in rows)
            )
            self.assertEqual(len(z.read("hold.csv").splitlines()), 5)

    def test_app(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(app.exception)
        app.selectbox[0].select("No video stream").run()
        self.assertEqual(len(app.dataframe[0].value), 4)
        app.slider[1].set_value(0.95).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[7].value, "2")


if __name__ == "__main__":
    unittest.main()
