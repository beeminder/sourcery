#!/usr/bin/env python3.14
"""Check the current checkout against the live transcript stores.

From the checkout, run python3.14 /path/to/sourcery/livequals.py.
Read each provider independently so its first refusal comes through
even when another provider would already have stopped an export.
This reads the stores afresh, without opening a page, ledger or cache.
"""

import os
import unittest
from pathlib import Path

import sourcery


class StoreQuals(unittest.TestCase):
  def test_stores(self):
    repo = Path.cwd().resolve()
    stores = vars(sourcery.discover_roots(os.environ))
    empty = dict.fromkeys(stores, ())
    for provider, paths in stores.items():
      with self.subTest(provider=provider):
        sourcery.collect(repo, sourcery.Roots(**(empty | {provider: paths})))


if __name__ == "__main__":
  unittest.main()
