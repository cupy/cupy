from __future__ import annotations

import unittest

import cupyx.scipy.fft as cp_fft


class TestFastLen(unittest.TestCase):

    def _is_fast_len(self, n):
        if n == 0:
            return True
        for p in (2, 3, 5, 7):
            while n % p == 0:
                n //= p
        return n == 1

    def test_next_fast_len(self):
        for in_value in range(2000):
            out_value = cp_fft.next_fast_len(in_value)
            assert self._is_fast_len(out_value)
            for i in range(in_value, out_value):
                assert not self._is_fast_len(i)

    def test_prev_fast_len(self):
        expected = 0
        for target in range(2000):
            if self._is_fast_len(target):
                expected = target
            assert cp_fft.prev_fast_len(target) == expected
            assert cp_fft.prev_fast_len(target, real=True) == expected

    def test_prev_fast_len_invalid_target(self):
        with self.assertRaises(ValueError):
            cp_fft.prev_fast_len(-1)
        with self.assertRaises(TypeError):
            cp_fft.prev_fast_len(2.5)
        with self.assertRaises(OverflowError):
            cp_fft.prev_fast_len(1 << 64)
