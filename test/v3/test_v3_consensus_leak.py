"""
Regression test for the memory leak in Consensus.refresh().

The bug: every CONSENSUS_ARRIVED event triggers refresh(), which replaces
self.consensus and self.nodes with freshly-parsed stem descriptor objects.
The old objects hold internal cross-references (raw content strings, parsed
OrderedDicts, PGP blocks) that prevent the GC from reclaiming them promptly.
Over many refresh cycles this causes steady ~8 MB/day growth that eventually
OOM-kills the container.

The fix: explicitly null out back-references on old Node/consensus objects
and call gc.collect() after each refresh.
"""

import gc
import weakref
import unittest
import datetime
from unittest import mock

from onionbalance.hs_v3 import consensus


class FakeNode:
    """Lightweight stand-in for tor_node.Node that supports weakrefs."""
    def __init__(self, i):
        self.microdescriptor = FakeDesc(f"mdigest{i}")
        self.routerstatus = FakeDesc(f"FP{i}")


class FakeDesc:
    """Tiny object to stand in for microdescriptor / routerstatus."""
    def __init__(self, val):
        self.val = val


def _make_fake_nodes(n=50):
    return [FakeNode(i) for i in range(n)]


def _make_mock_consensus():
    """Mock NetworkStatusDocumentV3 with valid is_live() dates."""
    now = datetime.datetime.utcnow()
    mc = mock.MagicMock()
    mc.valid_after = now
    mc.valid_until = now + datetime.timedelta(hours=3)
    return mc


class TestConsensusRefreshMemoryLeak(unittest.TestCase):
    """Verify that Consensus.refresh() does not leak old descriptor objects."""

    @mock.patch("onionbalance.hs_v3.consensus.Consensus._initialize_nodes")
    @mock.patch("onionbalance.hs_v3.consensus.NetworkStatusDocumentV3")
    @mock.patch("onionbalance.hs_v3.onionbalance.my_onionbalance")
    def test_old_objects_collected_after_refresh(
        self, mock_ob, mock_nsv3, mock_init
    ):
        """
        After refresh() replaces the consensus and nodes, the old objects
        should become unreferenced and be collected by gc.collect().
        """
        mock_ob.controller.get_md_consensus.return_value = "fake consensus"
        # side_effect so each call returns a FRESH mock (not the same object)
        mock_nsv3.side_effect = lambda _arg: _make_mock_consensus()
        mock_init.side_effect = lambda: _make_fake_nodes(50)

        c = consensus.Consensus(do_refresh_consensus=False)

        # First refresh — populates self.consensus and self.nodes
        c.refresh()
        self.assertIsNotNone(c.consensus)
        self.assertIsNotNone(c.nodes)

        # Create weak references to the first-round objects
        old_consensus_ref = weakref.ref(c.consensus)
        old_node_refs = [weakref.ref(n) for n in c.nodes]

        # Run several more refresh cycles
        for _ in range(5):
            c.refresh()
            gc.collect()

        # After GC, the old consensus and node objects should be dead
        self.assertIsNone(
            old_consensus_ref(),
            "Old consensus object was NOT collected — memory leak!",
        )
        alive = [ref() for ref in old_node_refs if ref() is not None]
        self.assertEqual(
            alive, [],
            f"{len(alive)} old Node objects were NOT collected — memory leak!",
        )

    @mock.patch("onionbalance.hs_v3.consensus.Consensus._initialize_nodes")
    @mock.patch("onionbalance.hs_v3.consensus.NetworkStatusDocumentV3")
    @mock.patch("onionbalance.hs_v3.onionbalance.my_onionbalance")
    def test_old_consensus_preserved_when_new_not_live(
        self, mock_ob, mock_nsv3, mock_init
    ):
        """
        If a new consensus is not live, the old live one should be
        preserved (not replaced, not leaked).
        """
        mock_ob.controller.get_md_consensus.return_value = "fake consensus"

        call_count = [0]

        def alternating_consensus(_arg):
            call_count[0] += 1
            mc = _make_mock_consensus()
            if call_count[0] > 1:
                # Make the second consensus non-live
                mc.valid_after = datetime.datetime.utcnow() - datetime.timedelta(days=2)
                mc.valid_until = datetime.datetime.utcnow() - datetime.timedelta(days=2)
            return mc

        mock_nsv3.side_effect = alternating_consensus
        mock_init.return_value = _make_fake_nodes(10)

        c = consensus.Consensus(do_refresh_consensus=False)

        # First refresh succeeds
        c.refresh()
        original_consensus = c.consensus
        original_nodes = c.nodes
        self.assertIsNotNone(original_consensus)

        # Second refresh gets a non-live consensus — old one should be kept
        c.refresh()
        self.assertIs(
            c.consensus, original_consensus,
            "Old live consensus should be preserved when new one is not live",
        )
        self.assertIs(
            c.nodes, original_nodes,
            "Old nodes should be preserved when new consensus is not live",
        )


if __name__ == "__main__":
    unittest.main()
