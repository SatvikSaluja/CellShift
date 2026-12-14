import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from cellshift import gdsc


class ReleaseTests(unittest.TestCase):
    def test_cache_recovery_checks_workbook_first(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / gdsc.SOURCE.rsplit('/', 1)[1]
            raw.write_bytes(b'release')
            expected = pd.DataFrame({'AUC': [0.12345678901234567]})
            with patch.object(gdsc, 'SHA256', gdsc.digest(raw)), patch.object(
                pd, 'read_excel', return_value=expected
            ) as read:
                for _ in range(2):
                    pd.testing.assert_frame_equal(gdsc.responses(root), expected, check_exact=True)
                read.assert_called_once()
                (root/'response.csv').write_text('AUC\n0\n')
                pd.testing.assert_frame_equal(gdsc.responses(root), expected, check_exact=True)
                (root/'cache.json').write_text('{')
                gdsc.responses(root)
                self.assertEqual(read.call_count, 3)
                raw.write_bytes(b'wrong release')
                with self.assertRaises(ValueError):
                    gdsc.responses(root)

    def test_partial_download_is_never_installed(self):
        def interrupt(url, dest):
            dest.write_bytes(b'partial')
            raise OSError('interrupted')
        with tempfile.TemporaryDirectory() as temp, patch.object(
            gdsc.urllib.request, 'urlretrieve', side_effect=interrupt
        ):
            root = Path(temp)/'new'
            with self.assertRaises(OSError):
                gdsc.verified(root, gdsc.SOURCE, gdsc.SHA256)
            self.assertEqual(list(root.iterdir()), [])
