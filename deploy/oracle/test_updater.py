"""Safety tests run in a temporary tree with no system service/network access."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('updater', Path(__file__).with_name('updater.py'))
u = importlib.util.module_from_spec(spec)
spec.loader.exec_module(u)


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.unit = self.root / 'service'
        self.unit.write_text('OLD UNIT')
        self.flag = self.root / 'maintenance'
        self.legacy = self.root / 'legacy'
        self.legacy.mkdir()
        (self.root / 'backups').mkdir()
        self.release = self.root / 'release'
        self.release.mkdir()
        for name, value in [('ROOT', self.root), ('UNIT', self.unit), ('FLAG', self.flag), ('LEGACY', self.legacy)]:
            p = patch.object(u, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.calls = []
        for name in ['identity', 'healthy', 'public_health', 'backup_data']:
            p = patch.object(u, name)
            p.start()
            self.addCleanup(p.stop)
        self.system = patch.object(u, 'systemctl', side_effect=lambda *a, **k: self.calls.append(a))
        self.system.start()
        self.addCleanup(self.system.stop)
        p = patch.object(u.time, 'sleep')
        p.start()
        self.addCleanup(p.stop)
        p = patch.object(u, 'run', return_value='503')
        p.start()
        self.addCleanup(p.stop)

    def activate(self):
        with patch.object(u, 'status', return_value={'busy': False}):
            u.activate(self.release, 'a' * 40)

    def test_busy_does_not_stop_service(self):
        with patch.object(u, 'status', return_value={'busy': True}):
            with self.assertRaisesRegex(RuntimeError, '正在处理'):
                u.activate(self.release, 'a' * 40)
        self.assertFalse(self.calls)
        self.assertFalse(self.flag.exists())
        self.assertEqual(self.unit.read_text(), 'OLD UNIT')

    def test_success_keeps_original_data_and_records_commit(self):
        (self.legacy / 'quota.db').write_text('data')
        self.activate()
        self.assertEqual((self.root / 'current').resolve(), self.release)
        self.assertEqual((self.root / 'shared').resolve(), self.legacy)
        self.assertEqual((self.legacy / 'quota.db').read_text(), 'data')
        self.assertEqual(u.read(self.root / 'deployed.json')['commit'], 'a' * 40)
        self.assertIn('WMC_DEPLOY_COMMIT=' + 'a' * 40, self.unit.read_text())
        self.assertFalse(self.flag.exists())
        self.assertFalse((self.root / 'transaction.json').exists())

    def test_failed_start_restores_unit_and_current(self):
        old = self.root / 'old'
        old.mkdir()
        u.link(self.root / 'current', old)
        u.save(self.root / 'deployed.json', {'commit': 'old'})
        with patch.object(u, 'healthy', side_effect=[RuntimeError('bad start'), None]):
            with self.assertRaisesRegex(RuntimeError, 'bad start'):
                self.activate()
        self.assertEqual(self.unit.read_text(), 'OLD UNIT')
        self.assertEqual((self.root / 'current').resolve(), old)
        self.assertEqual(u.read(self.root / 'deployed.json')['commit'], 'old')
        self.assertFalse(self.flag.exists())

    def test_failed_backup_restores_legacy_without_current_link(self):
        with patch.object(u, 'backup_data', side_effect=RuntimeError('disk full')):
            with self.assertRaisesRegex(RuntimeError, 'disk full'):
                self.activate()
        self.assertEqual(self.unit.read_text(), 'OLD UNIT')
        self.assertFalse((self.root / 'current').exists())
        self.assertIn(('start', u.SERVICE), self.calls)

    def test_failed_public_check_rolls_back_metadata(self):
        with patch.object(u, 'public_health', side_effect=RuntimeError('bad proxy')):
            with self.assertRaisesRegex(RuntimeError, 'bad proxy'):
                self.activate()
        self.assertEqual(self.unit.read_text(), 'OLD UNIT')
        self.assertFalse((self.root / 'deployed.json').exists())

    def test_crash_recovery_restores_transaction(self):
        self.unit.write_text('NEW UNIT')
        self.flag.touch()
        u.save(self.root / 'transaction.json', {'unit': 'OLD UNIT', 'current': None})
        u.recover()
        self.assertEqual(self.unit.read_text(), 'OLD UNIT')
        self.assertFalse(self.flag.exists())
        self.assertFalse((self.root / 'transaction.json').exists())


if __name__ == '__main__':
    unittest.main()
