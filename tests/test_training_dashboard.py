import io
import unittest
from unittest.mock import patch

from rich.console import Console
from models.training_dashboard import TrainingDashboard


class Terminal(io.StringIO):
    def isatty(self):
        return True


class TrainingDashboardTests(unittest.TestCase):
    def test_plain_and_redirected_streams_have_no_control_sequences(self):
        for stream, mode in ((io.StringIO(), 'auto'), (Terminal(), 'plain')):
            with TrainingDashboard(10, 3, mode, stream) as ui:
                self.assertFalse(ui.enabled)
                ui.start_phase('Training', 1)
                ui.update_batch(2, 10, .6)
            self.assertEqual(stream.getvalue(), '')

    def test_render_reports_validation_selection_state(self):
        ui = TrainingDashboard(10, 3)
        ui.start_phase('Validation', 2)
        ui.update_batch(4, 8, .65)
        ui.epoch_done(2, .6, .65, 1, .64, 1)
        stream = io.StringIO()
        Console(file=stream, width=60, color_system=None).print(ui.frame())
        output = stream.getvalue()
        self.assertIn('0.64000 (epoch 1)', output)
        self.assertIn('1 / 3', output)
        self.assertIn('Validation', output)
        self.assertNotIn('\033', output)

    def test_terminal_restored_after_exception(self):
        stream = Terminal()
        with patch.dict('os.environ', {'TERM': 'xterm-256color'}):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                with TrainingDashboard(10, 3, stream=stream) as ui:
                    self.assertTrue(ui.enabled)
                    raise RuntimeError('interrupted')
        output = stream.getvalue()
        self.assertIn('\033[?1049h', output)
        self.assertIn('\033[?1049l', output)
        self.assertIn('\033[?25h', output)
        self.assertIsNone(ui._live)


if __name__ == '__main__':
    unittest.main()
