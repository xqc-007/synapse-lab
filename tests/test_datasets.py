import unittest
import random

from synapse.datasets import split_indices


class HoldoutTests(unittest.TestCase):
    def test_partition_is_complete_and_disjoint(self):
        split = split_indices(11, evaluation_fraction=0.2)
        self.assertEqual(len(split.evaluation_indices), 3)
        self.assertEqual(len(split.training_indices), 8)
        self.assertFalse(set(split.training_indices) & set(split.evaluation_indices))
        self.assertEqual(sorted(split.training_indices + split.evaluation_indices),
                         list(range(11)))
        self.assertEqual(split.training_indices, tuple(sorted(split.training_indices)))
        self.assertEqual(split.evaluation_indices, tuple(sorted(split.evaluation_indices)))

    def test_seed_is_reproducible_and_local(self):
        state = random.getstate()
        first = split_indices(100, seed=7)
        self.assertEqual(first, split_indices(100, seed=7))
        self.assertNotEqual(first, split_indices(100, seed=8))
        self.assertEqual(state, random.getstate())

    def test_minimum_partition(self):
        split = split_indices(2, evaluation_fraction=0.5)
        self.assertEqual(len(split.training_indices), 1)
        self.assertEqual(len(split.evaluation_indices), 1)

    def test_invalid_arguments(self):
        for count, fraction in [(1, 0.2), (True, 0.2), (2, 0.9),
                                (10, 0), (10, 1), (10, float("nan"))]:
            with self.subTest(count=count, fraction=fraction):
                with self.assertRaises(ValueError):
                    split_indices(count, evaluation_fraction=fraction)
        with self.assertRaises(ValueError):
            split_indices(10, seed=True)


if __name__ == "__main__":
    unittest.main()
