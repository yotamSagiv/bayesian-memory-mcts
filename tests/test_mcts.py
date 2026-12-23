import unittest
import numpy as np
from typing import List, Any
from mcts import BayesianMCTS, DirichletNode
from game_state import AbstractGameState


# --- MOCK CLASSES FOR TESTING ---

class MockGameState(AbstractGameState):
    def __init__(self, name="root", legal_actions=None, is_terminal=False, reward=0.0):
        self.name = name
        self._legal_actions = legal_actions if legal_actions else []
        self._is_terminal = is_terminal
        self._reward = reward

    def get_legal_actions(self) -> List[Any]:
        return self._legal_actions

    def apply_action(self, action: Any) -> 'MockGameState':
        return action

    def is_terminal(self) -> bool:
        return self._is_terminal

    def get_reward(self) -> float:
        return self._reward

    def is_capture(self, a): return False

    def gives_check(self, a): return False

    def gives_mate(self, a): return False

    def __repr__(self): return f"State({self.name})"


class TestDirichletNode(unittest.TestCase):
    def setUp(self):
        self.prior = [1.0, 0.1, 0.1]
        self.node = DirichletNode(None, "root_action", self.prior)

    def test_initialization(self):
        """Test that priors are set correctly."""
        np.testing.assert_array_almost_equal(self.node.counts, np.array([1.0, 0.1, 0.1], dtype=np.float32))
        self.assertAlmostEqual(self.node.total_strength, 1.2, places=5)

        # Mu = (Win - Loss) / Total
        expected_mu = (1.0 - 0.1) / 1.2
        self.assertAlmostEqual(self.node.mu, expected_mu, places=5)

    def test_update_logic(self):
        self.node.update(1.0)
        self.assertEqual(self.node.counts[0], 2.0)
        self.node.update(-1.0)
        self.assertEqual(self.node.counts[2], 1.1)
        self.node.update(0.0)
        self.assertEqual(self.node.counts[1], 1.1)
        with self.assertRaises(ValueError):
            self.node.update(0.5)

    def test_memory_integration(self):
        samples = [1.0, 1.0, -1.0]
        self.node.integrate_memory_samples(samples)
        self.assertEqual(self.node.counts[0], 3.0)
        self.assertEqual(self.node.counts[2], 1.1)

    def test_force_certainty(self):
        """Test deterministic solver outcomes."""
        self.node.force_certainty(-1.0)

        self.assertEqual(self.node.counts[2], 1_000.0)

        self.assertEqual(self.node.counts[0], 0.0)
        self.assertEqual(self.node.solved_outcome, -1.0)


class TestBayesianMCTS(unittest.TestCase):
    def setUp(self):
        self.mcts = BayesianMCTS(enable_solver=True)

    def test_expand_action_value_check(self):
        """
        Scenario: Root -> Action 'WinMove' -> Terminal State (Reward=1.0).
        ACTION VALUE LOGIC:
            - Reward = 1.0 (Parent Won).
            - Child Node stores "Value for Parent".
            - Child Node should record a WIN (Index 0).
        """
        terminal_win = MockGameState(name="term", is_terminal=True, reward=1.0)
        root_state = MockGameState(name="root", legal_actions=[terminal_win])

        root_node = DirichletNode(None, None, self.mcts.prior)
        self.mcts._expand(root_node, root_state)

        child = root_node.children[terminal_win]

        # Expect High Wins (Index 0) because it's a good move for the parent
        self.assertGreater(child.counts[0], 900.0, "Child should record a Win (Index 0)")
        self.assertEqual(child.solved_outcome, 1.0)

    def test_expand_draw_perspective(self):
        terminal_draw = MockGameState(name="draw", is_terminal=True, reward=0.0)
        root_state = MockGameState(name="root", legal_actions=[terminal_draw])

        root_node = DirichletNode(None, None, self.mcts.prior)
        self.mcts._expand(root_node, root_state)

        child = root_node.children[terminal_draw]
        self.assertGreater(child.counts[1], 900.0, "Child should record Draw (Index 1)")
        self.assertEqual(child.solved_outcome, 0.0)

    def test_backpropagate_negamax(self):
        root = DirichletNode(None, None, self.mcts.prior)
        child = DirichletNode(root, "act1", self.mcts.prior)
        grandchild = DirichletNode(child, "act2", self.mcts.prior)

        # Grandchild action returns +1.0
        self.mcts._backpropagate(grandchild, 1.0)

        # Backprop adds exactly one count on top of the prior, alternating
        # Win/Loss up the path (negamax).
        w0, d0, l0 = self.mcts.prior
        self.assertAlmostEqual(grandchild.counts[0], w0 + 1.0, places=5)
        self.assertAlmostEqual(child.counts[2], l0 + 1.0, places=5)
        self.assertAlmostEqual(root.counts[0], w0 + 1.0, places=5)

    def test_vpi_calculation(self):
        node_certain = DirichletNode(None, None, [100, 0, 0])
        vpi = self.mcts.calculate_vpi(node_certain, -1.0)
        self.assertAlmostEqual(vpi, 0.0, places=5)

        node_uncertain = DirichletNode(None, None, [1, 1, 1])
        vpi_high = self.mcts.calculate_vpi(node_uncertain, 0.1)
        self.assertGreater(vpi_high, 0.0)

    def test_select_logic(self):
        root = DirichletNode(None, None, self.mcts.prior)
        child_a = DirichletNode(root, "A", [50, 0, 10])
        root.children["A"] = child_a
        child_b = DirichletNode(root, "B", [2, 1, 2])
        root.children["B"] = child_b

        selected = self.mcts._select(root)
        self.assertIn(selected, [child_a, child_b])

    def test_minimax_backup_propagates_deep_win_over_tempting_leaf(self):
        # A move whose only reply is a proven loss for the opponent is a
        # proven win, and must be chosen over a shallow high-mu leaf — this
        # is the deep-value propagation the backup exists for.
        root = DirichletNode(None, None, self.mcts.prior)
        root.is_expanded = True

        forced_win = DirichletNode(root, "forced_win", [1.0, 0.1, 20.0])
        forced_win.is_expanded = True
        losing_reply = DirichletNode(forced_win, "only_reply", self.mcts.prior)
        losing_reply.force_certainty(-1.0)
        forced_win.children["only_reply"] = losing_reply

        tempting_leaf = DirichletNode(root, "tempting_leaf", [100.0, 0.1, 0.1])

        root.children["forced_win"] = forced_win
        root.children["tempting_leaf"] = tempting_leaf
        self.mcts.root = root

        # forced_win's own counts say mu < 0; only the backup surfaces the win.
        self.assertLess(forced_win.mu, 0.0)
        self.assertEqual(self.mcts._best_root_child().action, "forced_win")

    def test_backup_reapplies_memory_prior(self):
        # The remembered move's searched line looks mildly bad (its reply is
        # good for the opponent), so a bare minimax would reject it. Memory
        # re-applied in the backup keeps it the chosen move.
        root = DirichletNode(None, None, self.mcts.prior)
        root.is_expanded = True

        remembered = DirichletNode(root, "remembered", [1.0, 0.1, 0.1])
        remembered.is_expanded = True
        remembered.memory_counts = np.array([50.0, 0.0, 0.0], dtype=np.float32)
        reply = DirichletNode(remembered, "reply", [5.0, 0.1, 0.1])  # opponent ahead in search
        remembered.children["reply"] = reply

        alt = DirichletNode(root, "alt", [1.0, 0.1, 0.5])  # mildly positive leaf
        root.children["remembered"] = remembered
        root.children["alt"] = alt
        self.mcts.root = root

        # Sanity: strip the memory and the bare minimax rejects "remembered".
        remembered.memory_counts = np.zeros(3, dtype=np.float32)
        self.assertEqual(self.mcts._best_root_child().action, "alt")
        # Restore memory -> "remembered" wins again.
        remembered.memory_counts = np.array([50.0, 0.0, 0.0], dtype=np.float32)
        self.assertEqual(self.mcts._best_root_child().action, "remembered")

    def test_memory_weight_scales_with_subtree_evidence(self):
        # Against a DEEPLY searched losing line (high effective sample size),
        # a single memory can't override, but a large dose can — the graded
        # weighting the distributional backup exists to produce.
        def build(n_mem):
            mcts = BayesianMCTS(enable_solver=True)
            root = DirichletNode(None, None, mcts.prior)
            root.is_expanded = True
            remembered = DirichletNode(root, "remembered", [1.0, 0.1, 0.1])
            remembered.is_expanded = True
            remembered.memory_counts = np.array([n_mem, 0.0, 0.0], dtype=np.float32)
            # Reply is strongly winning for the opponent AND heavily searched.
            reply = DirichletNode(remembered, "reply", [50.0, 0.1, 0.1])
            remembered.children["reply"] = reply
            alt = DirichletNode(root, "alt", [1.0, 0.1, 0.55])  # mildly positive (mu ~ 0.27)
            root.children["remembered"] = remembered
            root.children["alt"] = alt
            mcts.root = root
            return mcts

        # The reply is heavily settled (high effective N), so it takes a large
        # dose to override — the graded, evidence-weighted behavior.
        self.assertEqual(build(1)._best_root_child().action, "alt")           # weak memory yields
        self.assertEqual(build(500)._best_root_child().action, "remembered")  # strong memory wins

    def test_memory_counted_once_for_unexplored_move(self):
        # An unexplored move's counts already contain its memory, so the
        # decision must not fold it in again. Counted once, the remembered
        # move is worth 1/3 and loses to alt (~0.43); counted twice it would
        # be worth ~0.46 and win.
        root = DirichletNode(None, None, self.mcts.prior)
        root.is_expanded = True

        remembered = DirichletNode(root, "remembered", self.mcts.prior)
        remembered.integrate_memory_samples([1.0])
        remembered.update((0.3, 0.4, 0.3))
        alt = DirichletNode(root, "alt", [1.0, 0.5, 0.25])

        root.children["remembered"] = remembered
        root.children["alt"] = alt
        self.mcts.root = root

        self.assertAlmostEqual(remembered.mu, 1 / 3, places=5)
        self.assertEqual(self.mcts._best_root_child().action, "alt")

    def test_search_returns_backed_up_root_choice(self):
        root = DirichletNode(None, None, self.mcts.prior)
        root.is_expanded = True

        forced_win = DirichletNode(root, "forced_win", [1.0, 0.1, 20.0])
        forced_win.is_expanded = True
        losing_reply = DirichletNode(forced_win, "only_reply", self.mcts.prior)
        losing_reply.force_certainty(-1.0)
        forced_win.children["only_reply"] = losing_reply

        tempting_leaf = DirichletNode(root, "tempting_leaf", [100.0, 0.1, 0.1])

        root.children["forced_win"] = forced_win
        root.children["tempting_leaf"] = tempting_leaf
        self.mcts.root = root

        root_state = MockGameState(name="root", legal_actions=["forced_win", "tempting_leaf"])
        action, sims = self.mcts.search(root_state, max_simulations=0, vpi_threshold=0.0)

        self.assertEqual(action, "forced_win")
        self.assertEqual(sims, 0)

    def test_solver_propagation_win_or_logic(self):
        """Test Immediate Win Propagation (OR Logic)."""
        # Root -> Child A
        root = DirichletNode(None, None, self.mcts.prior)
        child_a = DirichletNode(root, "A", self.mcts.prior)
        root.children["A"] = child_a

        # If Child A is a WIN (+1.0) for Root
        self.mcts._propagate_solve_status(child_a, 1.0)

        # Child A is a Win
        self.assertEqual(child_a.solved_outcome, 1.0)

        # Root found a winning move -> Root is Solved.
        # NOTE: propagate_solve_status calls parent with -outcome.
        # So Root should have called its parent with -1.0.
        # But here we just check the attribute on root isn't broken,
        # or check if propagate recurses correctly.
        # Since root has no parent, the recursion stops, but we verified
        # Child A called parent.

        # To test recursion, let's check a deeper tree
        # Gp -> Parent -> Child (+1)
        grandparent = DirichletNode(None, None, self.mcts.prior)
        parent = DirichletNode(grandparent, "P", self.mcts.prior)
        grandparent.children["P"] = parent
        child = DirichletNode(parent, "C", self.mcts.prior)
        parent.children["C"] = child

        # Child is a WIN (+1) for Parent
        self.mcts._propagate_solve_status(child, 1.0)

        self.assertEqual(child.solved_outcome, 1.0)
        # Parent found a win. Parent is effectively a LOSS (-1) for Grandparent.
        self.assertEqual(parent.solved_outcome, -1.0)

    def test_solver_propagation_loss_and_logic(self):
        """Test All-or-Nothing Loss Propagation (AND Logic)."""
        #
        grandparent = DirichletNode(None, None, self.mcts.prior)

        # Parent is an Action taken from Grandparent
        parent = DirichletNode(grandparent, "P", self.mcts.prior)
        grandparent.children["P"] = parent

        # Parent has 2 possible responses (C1, C2)
        parent.total_legal_moves = 2

        c1 = DirichletNode(parent, "C1", self.mcts.prior)
        c2 = DirichletNode(parent, "C2", self.mcts.prior)
        parent.children["C1"] = c1
        parent.children["C2"] = c2

        # 1. Child 1 is proven Loss (-1.0)
        self.mcts._propagate_solve_status(c1, -1.0)
        self.assertIsNone(parent.solved_outcome, "Parent waits for all children")

        # 2. Child 2 is proven Loss (-1.0)
        # Now Parent sees ALL children are Losses.
        # Parent Node (Action P) becomes a WIN (+1.0) for the Grandparent player.
        # (Because Grandparent played P, and P forces the opponent to lose).

        # Propagate recurses: Parent(+1.0) -> Grandparent(-1.0).
        self.mcts._propagate_solve_status(c2, -1.0)

        # Grandparent sees that the move 'P' leads to a Win for the opponent.
        # Therefore, the state at Grandparent is a Loss (assuming P was the only move tested so far).
        self.assertEqual(grandparent.solved_outcome, -1.0)

    def test_solver_disabled(self):
        mcts_dumb = BayesianMCTS(enable_solver=False)

        root = DirichletNode(None, None, mcts_dumb.prior)
        terminal_win = MockGameState(name="term", is_terminal=True, reward=1.0)
        root_state = MockGameState(name="root", legal_actions=[terminal_win])

        mcts_dumb._expand(root, root_state)
        child_node = root.children[terminal_win]

        # Action Value Check: Counts should represent Win (Index 0)
        self.assertGreater(child_node.counts[0], 100.0)
        self.assertIsNone(child_node.solved_outcome)


if __name__ == "__main__":
    unittest.main()
