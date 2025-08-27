import unittest
from logsage import arith

class TestMath(unittest.TestCase):
    def test_plus(self):
        # Arrange
        a = 1
        b = 2
        expected_result = 3

        # Act
        result = arith.plus(a, b)

        # Assert
        assert result == expected_result, "Result isn't correct" 