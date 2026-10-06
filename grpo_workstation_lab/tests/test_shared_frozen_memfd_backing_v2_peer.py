"""Reuse exact small v1 fixture bodies with the isolated corrected v2 class."""
import types
import unittest
from unittest.mock import patch

import shared_frozen_memfd_backing_v1 as original
import shared_frozen_memfd_backing_v2 as corrected
import test_shared_frozen_memfd_backing_v1 as author_v1
import test_shared_frozen_memfd_backing_v1_peer as peer_v1

fixture_api = types.SimpleNamespace(**{**vars(original),
    'FrozenMemfdBacking': corrected.FrozenMemfdBacking})


class OriginalBackingFixturesOnV2(author_v1.FrozenBackingTests):
    def setUp(self):
        self.binding = patch.object(author_v1, 'backing', fixture_api)
        self.binding.start()
        self.addCleanup(self.binding.stop)
        super().setUp()


class OriginalCreatorRegressionOnV2(peer_v1.CreatorOwnerLifetimePeer):
    def setUp(self):
        self.binding = patch.object(peer_v1, 'backing', fixture_api)
        self.binding.start()
        self.addCleanup(self.binding.stop)


if __name__ == '__main__':
    unittest.main()
