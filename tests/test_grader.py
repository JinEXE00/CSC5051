import unittest

from src.grader import equivalent_answers, extract_final_answer, grade_response


class ExtractFinalAnswerTests(unittest.TestCase):
    def test_final_answer_tag(self):
        self.assertEqual(extract_final_answer("Final answer: 42").extracted_answer, "42")

    def test_boxed_inside_final_answer_tag(self):
        result = extract_final_answer(r"Final answer: \boxed{42}")
        self.assertEqual((result.extraction_method, result.extracted_answer),
                         ("final_answer_tag", "42"))

    def test_boxed_answer_after_explanatory_text_inside_final_answer(self):
        result = extract_final_answer(r"Final answer: The result is \boxed{42}.")
        self.assertEqual(result.extracted_answer, "42")

    def test_boxed_fallback(self):
        result = extract_final_answer(r"Work shown. The result is \boxed{42}.")
        self.assertEqual((result.extraction_method, result.extracted_answer),
                         ("boxed_fallback", "42"))

    def test_nested_boxed_braces(self):
        result = extract_final_answer(r"\boxed{\frac{1}{1+1}}")
        self.assertEqual(result.extracted_answer, r"\frac{1}{1+1}")

    def test_negative_fraction_decimal_and_latex(self):
        self.assertTrue(equivalent_answers("-0.5", r"-\frac{1}{2}"))
        self.assertTrue(equivalent_answers(r"\sqrt{4}", "2"))

    def test_pi_is_not_corrupted_by_imaginary_unit_normalization(self):
        self.assertTrue(equivalent_answers("pi", r"\pi"))

    def test_currency_and_thousands_separators(self):
        self.assertTrue(equivalent_answers("$1,200.00", "1200"))
        self.assertTrue(equivalent_answers(r"\$1,200", "1200"))

    def test_coordinate_tuple_commas_are_preserved(self):
        self.assertTrue(equivalent_answers("(1, 2)", "(1,2)"))

    def test_last_marker_wins(self):
        result = extract_final_answer("Final answer: 42\nFinal answer:")
        self.assertEqual(result.extraction_method, "failed")
        self.assertIsNone(result.extracted_answer)

    def test_derivation_number_is_not_guessed(self):
        result = extract_final_answer("We calculate 8 * 9 = 72. Then continue reasoning.")
        self.assertEqual(result.parse_status, "parse_failure")

    def test_restricted_trailing_fallback(self):
        result = extract_final_answer("The computed result is below.\n-3/4")
        self.assertEqual((result.extraction_method, result.extracted_answer),
                         ("trailing_fallback", "-3/4"))

    def test_unparseable_reference_is_ungradable(self):
        result = grade_response("Final answer: 42", "not a mathematical answer")
        self.assertFalse(result["gradable"])
        self.assertEqual(result["grading_status"], "ungradable")

    def test_empty_and_truncated(self):
        self.assertEqual(extract_final_answer("").parse_status, "parse_failure")
        self.assertEqual(extract_final_answer("Final answer:").parse_status, "parse_failure")

    def test_grade_record_keeps_raw_and_fields(self):
        result = grade_response("Final answer: 42", "42")
        self.assertEqual(result["raw_response"], "Final answer: 42")
        self.assertEqual(result["extraction_method"], "final_answer_tag")
        self.assertEqual(result["parse_status"], "parsed")
        self.assertTrue(result["is_correct"])


if __name__ == "__main__":
    unittest.main()
