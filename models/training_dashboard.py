"""Cyan/magenta Rich training telemetry, with plain redirected logs."""
import os
import sys
import time

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn
from rich.table import Table
from rich.text import Text

from data_collection.dashboard import duration


class TrainingDashboard:
    def __init__(self, epochs, patience, mode='auto', stream=None):
        self.console = Console(file=stream if stream is not None else sys.stderr, highlight=False)
        self.enabled = mode != 'plain' and self.console.is_terminal and os.environ.get('TERM') != 'dumb'
        self.epochs, self.patience = epochs, patience
        self.started = time.monotonic()
        self.epoch = self.completed_epochs = self.batch = self.batches = 0
        self.phase = 'Loading dataset'
        self.context = ''
        self.batch_loss = None
        self.best_epoch, self.best_loss, self.stale = 0, None, 0
        self.history = []
        self._live = None

    def __enter__(self):
        if self.enabled:
            self._live = Live(console=self.console, screen=True, refresh_per_second=4,
                              get_renderable=self.frame)
            try:
                self._live.start(refresh=True)
            except BaseException:
                self.__exit__(None, None, None)
                raise
        return self

    def __exit__(self, *exc):
        if self._live is not None:
            live, self._live = self._live, None
            live.stop()

    def loading(self, lines):
        self.phase = f'Loading dataset: {lines:,} lines read'

    def start_phase(self, name, epoch=None):
        self.phase = name
        if epoch is not None:
            self.epoch = epoch
        self.batch = self.batches = 0
        self.batch_loss = None

    def update_batch(self, batch, batches, loss):
        self.batch, self.batches, self.batch_loss = batch, batches, loss

    def epoch_done(self, epoch, train_loss, validation_loss, best_epoch, best_loss, stale):
        self.completed_epochs = epoch
        self.best_epoch, self.best_loss, self.stale = best_epoch, best_loss, stale
        self.history = (self.history + [(epoch, train_loss, validation_loss)])[-5:]

    def frame(self):
        progress = Progress(TextColumn('{task.description}'), BarColumn(bar_width=None, style='grey23', complete_style='cyan'),
                            TaskProgressColumn(), expand=True, auto_refresh=False)
        progress.add_task('Epochs', total=self.epochs, completed=self.completed_epochs)
        progress.add_task('Batches', total=max(1, self.batches), completed=self.batch)
        elapsed = time.monotonic() - self.started
        timing = Text(f'UP {duration(elapsed)}', style='dim')
        best = '—' if self.best_loss is None else f'{self.best_loss:.5f} (epoch {self.best_epoch})'
        details = Table.grid(expand=True, padding=(0, 1))
        details.add_column(style='dim'); details.add_column(justify='right')
        details.add_row('EPOCH', f'{self.epoch} / {self.epochs}')
        details.add_row('BATCH', f'{self.batch:,} / {self.batches:,}')
        details.add_row('RUNNING BCE', '—' if self.batch_loss is None else f'{self.batch_loss:.5f}')
        details.add_row('BEST VALIDATION BCE', best)
        details.add_row('PATIENCE USED', f'{self.stale} / {self.patience}')
        recent = Table(expand=True, header_style='bold magenta')
        recent.add_column('Epoch', justify='right')
        recent.add_column('Train BCE', justify='right')
        recent.add_column('Validation BCE', justify='right')
        for epoch, train_loss, val_loss in self.history:
            recent.add_row(str(epoch), f'{train_loss:.5f}', f'{val_loss:.5f}')
        return Group(Text('CLASH / SYNERGY  //  NEURAL TRAINING', style='bold magenta'),
                     Text(self.context, style='dim'),
                     Panel(Group(Text(self.phase, style='bold cyan'), progress, timing),
                           title='[bold cyan]LIVE TRAINING', border_style='cyan'),
                     Panel(details, title='[bold magenta]MODEL / VALIDATION', border_style='magenta'),
                     recent, Text('CTRL+C  stop training', style='dim'))

    def summary(self, report, output):
        table = Table(expand=True, header_style='bold cyan')
        table.add_column('Split')
        for name in ('Accuracy', 'ROC-AUC', 'BCE', 'Brier'):
            table.add_column(name, justify='right')
        for name in ('training', 'validation', 'test'):
            if name not in report:
                continue
            values = report[name]
            table.add_row(name, f"{values['accuracy']:.2%}", f"{values['roc_auc']:.5f}",
                          f"{values['log_loss']:.5f}", f"{values['brier_score']:.5f}")
        context = Text(f"{report['attention_mode']} | {report['feature_mode']} | "
                       f"{report['parameter_count']:,} parameters\n"
                       f"Best epoch: {report['best_epoch_1_based']} | "
                       f"Stopped: {report['stopped_by']}\nSaved: {output.resolve()}")
        self.console.print(Panel(Group(context, table), title='[bold magenta]TRAINING COMPLETE',
                                 border_style='cyan'))
