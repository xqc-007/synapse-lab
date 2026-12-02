import unittest
import random

from synapse.datasets import split_indices, stratified_split_indices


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


class StratifiedHoldoutTests(unittest.TestCase):
    def test_imbalanced_proportions(self):
        labels = [0] * 90 + [1] * 10
        split = stratified_split_indices(labels)
        self.assertEqual(len(split.evaluation_indices), 20)
        self.assertEqual(sum(labels[i] for i in split.evaluation_indices), 2)
        self.assertEqual(sorted(split.training_indices + split.evaluation_indices),
                         list(range(100)))

    def test_all_feasible_small_partitions(self):
        for n0 in range(2, 9):
            for n1 in range(2, 9):
                labels = [0] * n0 + [1] * n1
                for count in range(2, len(labels) - 1):
                    split = stratified_split_indices(
                        labels, evaluation_fraction=(count - 0.5) / len(labels))
                    self.assertEqual(len(split.evaluation_indices), count)
                    for indices in (split.training_indices, split.evaluation_indices):
                        self.assertEqual({labels[i] for i in indices}, {0, 1})
                    self.assertFalse(set(split.training_indices) & set(split.evaluation_indices))

    def test_reproducibility(self):
        labels = [0, 1] * 20
        state = random.getstate()
        self.assertEqual(stratified_split_indices(labels), stratified_split_indices(labels))
        self.assertEqual(state, random.getstate())

    def test_invalid_labels_and_sizes(self):
        for labels in ([], [0, 0, 1], [0, 0, 1, True], [0, 0, 1, 2]):
            with self.assertRaises(ValueError):
                stratified_split_indices(labels)
        with self.assertRaises(ValueError):
            stratified_split_indices([0, 0, 1, 1], evaluation_fraction=0.9)


if __name__ == "__main__":
    unittest.main()
