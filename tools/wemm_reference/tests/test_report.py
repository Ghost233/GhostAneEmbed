import unittest

from wemm_reference.report import CheckResult, render_case_report, render_summary


class ReportTest(unittest.TestCase):
    def test_case_report_shows_input_expected_actual(self):
        text = render_case_report(
            case_id="text-en-basic",
            text="hello",
            tokens=["<|im_start|>", "user", "hello"],
            checks=[CheckResult(name="native_dimension", expected="1024",
                                actual="1024", passed=True)],
        )
        self.assertIn("text-en-basic", text)
        self.assertIn("hello", text)
        self.assertIn("native_dimension", text)
        self.assertIn("1024", text)
        self.assertIn("PASS", text)

    def test_failure_is_marked(self):
        text = render_case_report(
            case_id="a", text="x", tokens=["x"],
            checks=[CheckResult(name="unit_norm", expected="1.0",
                                actual="0.5", passed=False)])
        self.assertIn("FAIL", text)
        self.assertNotIn("PASS", text)

    def test_summary_counts(self):
        text = render_summary({"a": [CheckResult("x", "1", "1", True)],
                               "b": [CheckResult("y", "1", "0", False)]})
        self.assertIn("2 checks", text)
        self.assertIn("1 passed", text)
        self.assertIn("1 failed", text)


if __name__ == "__main__":
    unittest.main()
