import unittest
import re

from attribution_analyzer.utils import convert_numbers_to_token, convert_only_numbers_to_token

class TestNumberConversion(unittest.TestCase):
    
    def test_convert_numbers_to_token_with_numbers(self):
        text = "I have 2 apples and 10 oranges."
        result = convert_numbers_to_token(text)
        expected = "I have <NUMBER> apples and <NUMBER> oranges."
        self.assertEqual(result, expected)
        
    def test_convert_numbers_to_token_without_numbers(self):
        text = "I have apples and oranges."
        result = convert_numbers_to_token(text)
        expected = "I have apples and oranges."
        self.assertEqual(result, expected)

    def test_convert_numbers_to_token_with_mixed_text(self):
        text = "My phone number is 12345abc678."
        result = convert_numbers_to_token(text)
        expected = "My phone number is <NUMBER>abc<NUMBER>."
        self.assertEqual(result, expected)

    def test_convert_only_numbers_to_token_with_numbers(self):
        text = "I have 2 apples and 10 oranges."
        result = convert_only_numbers_to_token(text)
        expected = "I have <NUMBER> apples and <NUMBER> oranges."
        self.assertEqual(result, expected)

    def test_convert_only_numbers_to_token_without_numbers(self):
        text = "I have apples and oranges."
        result = convert_only_numbers_to_token(text)
        expected = "I have apples and oranges."
        self.assertEqual(result, expected)
    
    def test_convert_only_numbers_to_token_with_mixed_text(self):
        text = "My phone number is 12345abc678."
        result = convert_only_numbers_to_token(text)
        expected = "My phone number is 12345abc678."
        self.assertEqual(result, expected)

    def test_convert_only_numbers_to_token_with_isolated_numbers(self):
        text = "There are 10 cats and 200 dogs."
        result = convert_only_numbers_to_token(text)
        expected = "There are <NUMBER> cats and <NUMBER> dogs."
        self.assertEqual(result, expected)

    def test_custom_token_in_convert_numbers_to_token(self):
        text = "There are 3 cars and 5 trucks."
        result = convert_numbers_to_token(text, token="*NUM*")
        expected = "There are *NUM* cars and *NUM* trucks."
        self.assertEqual(result, expected)

    def test_custom_token_in_convert_only_numbers_to_token(self):
        text = "I have 12 cats and 5 dogs."
        result = convert_only_numbers_to_token(text, token="*NUM*")
        expected = "I have *NUM* cats and *NUM* dogs."
        self.assertEqual(result, expected)

if __name__ == '__main__':
    unittest.main()