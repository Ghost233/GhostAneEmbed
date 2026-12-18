import json
import tempfile
import unittest
from pathlib import Path

from wemm_reference.cases import Case, load_cases, validate_cases


class CasesTest(unittest.TestCase):
    def write(self, payload):
        handle = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(payload, handle)
        handle.close()
        return Path(handle.name)

    def test_loads_minimal_text_cases(self):
        path = self.write([{"id": "a", "text": "hello"}])
        self.assertEqual(load_cases(path), [Case(id="a", text="hello")])

    def test_accepts_object_with_cases_key(self):
        path = self.write({"cases": [{"id": "a", "text": "hello"}]})
        self.assertEqual(load_cases(path), [Case(id="a", text="hello")])

    def test_rejects_duplicate_ids(self):
        with self.assertRaises(ValueError):
            validate_cases([{"id": "a", "text": "1"}, {"id": "a", "text": "2"}])

    def test_rejects_missing_or_non_string_text(self):
        for row in ({"id": "a"}, {"id": "a", "text": 3}, {"text": "x"}):
            with self.assertRaises(ValueError):
                validate_cases([row])

    def test_rejects_unknown_keys(self):
        with self.assertRaises(ValueError):
            validate_cases([{"id": "a", "text": "x", "image": "y.png"}])

    def test_rejects_media_samples_explicitly(self):
        with self.assertRaisesRegex(ValueError, "multimodal"):
            validate_cases([{"id": "a", "text": "x", "media": []}])

    def test_rejects_invalid_id(self):
        for case_id in ("", "A b", "x" * 65, "a/b"):
            with self.assertRaises(ValueError):
                validate_cases([{"id": case_id, "text": "x"}])

    def test_json_roundtrip_is_replayable(self):
        cases = [Case(id="a", text="中文 mixed text", notes="n")]
        self.assertEqual(validate_cases(json.loads(json.dumps([c.to_json() for c in cases]))), cases)


if __name__ == "__main__":
    unittest.main()
