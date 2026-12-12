"""Offline unit checks for the first shared training components."""
import importlib.util
import unittest
import numpy as np
import matplotlib
matplotlib.use("Agg")
from python_modules.metrics.classification import classification_metrics
from python_modules.core.history import epoch_axis, plot_history
from python_modules.core.classification_visualization import plot_classification_predictions
from python_modules.core.callbacks import EarlyStopping, ModelCheckpoint, PredictionVisualizer
from types import SimpleNamespace


class ComponentTests(unittest.TestCase):
    def test_display_epochs_start_at_one_and_keep_endpoints(self):
        epochs, ticks = epoch_axis(range(24))
        self.assertEqual((epochs.iloc[0], epochs.iloc[-1]), (1, 24))
        self.assertEqual((ticks[0], ticks[-1]), (1, 24))
        epochs, ticks = epoch_axis([1])
        self.assertEqual(epochs.tolist(), [1])
        self.assertEqual(ticks, [1])

    def test_preview_only_after_completed_epoch(self):
        events = []
        callback = PredictionVisualizer(lambda *_: None, last_epoch=8)
        callback._show = lambda model, epoch: events.append(epoch)
        trainer = SimpleNamespace(model=None, history=[], stop_training=False)
        callback.on_fit_ready(trainer)
        for epoch in range(1, 5):
            trainer.stop_training = epoch == 4
            callback.on_epoch_end(trainer, {"epoch": epoch})
        self.assertEqual(events, [1, 4])
        periodic = PredictionVisualizer(lambda *_: None, every_n_epochs=3)
        periodic._show = lambda model, epoch: events.append(epoch)
        events.clear()
        periodic.on_fit_ready(trainer)
        self.assertEqual(events, [])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_custom_loss_resume_identity(self):
        import torch
        from python_modules.core.trainer import Trainer

        def signature(loss_id):
            model = torch.nn.Linear(2, 2)

            def loss(logits, labels):
                return torch.nn.functional.cross_entropy(logits, labels)

            trainer = Trainer(model=model, loss=loss, optimizer=torch.optim.AdamW(model.parameters()),
                              metrics={}, loss_identity=loss_id)
            return trainer._signature()

        self.assertEqual(signature("cross-entropy-v1"), signature("cross-entropy-v1"))
        self.assertNotEqual(signature("cross-entropy-v1"), signature("cross-entropy-v2"))

    def test_metric_subset_and_aggregation(self):
        metrics = classification_metrics(3, ["accuracy", "macro_f1"])
        y = np.array([0, 1, 2, 2])
        z = np.eye(3)[[0, 1, 0, 2]]
        self.assertEqual(list(metrics), ["accuracy", "macro_f1"])
        self.assertAlmostEqual(metrics["accuracy"](y,z), .75)
        self.assertAlmostEqual(metrics["macro_f1"](y,z), (2/3 + 1 + 2/3)/3)

    def test_plot_dynamic(self):
        fig = plot_history([{"epoch":1,"train_loss":1,"val_loss":2,"train_accuracy":.4,"val_accuracy":.3}])
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(len(fig.axes[0].lines), 2)

    def test_prediction_plot(self):
        fig = plot_classification_predictions(np.zeros((3,4,4,3)), [0,1,1],
                    [[3,1],[1,3],[3,1]], ["a","b"], num_samples=3)
        self.assertEqual(len(fig.axes),3)

    def test_callback_patience(self):
        t = SimpleNamespace(log_keys={"val_loss"}, stop_training=False, verbose=False)
        callback = EarlyStopping(patience=1)
        callback.on_fit_begin(t)
        callback.on_epoch_end(t,{"val_loss":1})
        self.assertFalse(t.stop_training)
        callback.on_epoch_end(t,{"val_loss":2})
        self.assertTrue(t.stop_training)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_cnn_and_trainer(self):
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from python_modules.models.cnn import CNN
        from python_modules.core.trainer import Trainer
        model = CNN(3,9)
        self.assertEqual(sum(p.numel() for p in model.parameters()),94857)
        self.assertEqual(list(model.state_dict())[0], "0.weight")
        alternative = CNN(1,2,filters=[4,8],batch_norm=False,dropout=0,activation="gelu")
        x,y = torch.randn(4,1,8,8),torch.tensor([0,1,0,1])
        dl = DataLoader(TensorDataset(x,y),batch_size=2)
        cb = ModelCheckpoint(monitor="val_accuracy")
        t = Trainer(model=alternative,loss=torch.nn.CrossEntropyLoss(),
                   optimizer=torch.optim.AdamW(alternative.parameters()),
                   metrics=classification_metrics(2,["accuracy"]),callbacks=[cb],verbose=False)
        h = t.fit(dl,dl,epochs=2)
        self.assertEqual(len(h),2)
        self.assertIn("val_loss",h)
        self.assertIn("train_accuracy",h)
        self.assertEqual(set(t.evaluate(dl)),{"loss","accuracy"})
        self.assertIsNotNone(cb.best_epoch)
        t.callbacks=[]
        self.assertEqual(len(t.fit(dl,epochs=1)),1)



@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
class ResumeTests(unittest.TestCase):
    """Authored for the user to run; not executed during this refactor."""
    def test_epoch_boundary_resume_and_best_checkpoint(self):
        import random
        import tempfile
        from pathlib import Path
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from python_modules.models.cnn import CNN
        from python_modules.core.trainer import Trainer
        from python_modules.core.callbacks import ReduceLROnPlateau

        def build(path, *, resume=False, identity="test-cohort", total=4):
            random.seed(11)
            np.random.seed(11)
            torch.manual_seed(11)
            model = CNN(1,2,filters=[4],batch_norm=False,dropout=.2)
            x = torch.arange(8*8*8,dtype=torch.float32).reshape(8,1,8,8)/512
            y = torch.tensor([0,1]*4)
            train = DataLoader(TensorDataset(x,y),batch_size=2,shuffle=True,
                               generator=torch.Generator().manual_seed(17))
            val = DataLoader(TensorDataset(x,y),batch_size=4,
                             generator=torch.Generator().manual_seed(19))
            best = ModelCheckpoint("val_accuracy")
            t = Trainer(model=model,loss=torch.nn.CrossEntropyLoss(),
                optimizer=torch.optim.AdamW(model.parameters(),lr=.001),
                metrics=classification_metrics(2,["accuracy"]),
                callbacks=[best,ReduceLROnPlateau("val_loss", patience=1)],
                resume_checkpoint=path,resume_training=resume,
                experiment_id=identity,verbose=False)
            return t,t.fit(train,val,epochs=total),best

        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            full, full_h, full_best=build(root/"full.pt")
            _, partial_h, _=build(root/"resume.pt",total=2)
            resumed, resumed_h, resumed_best=build(root/"resume.pt",resume=True,total=4)
            self.assertEqual(list(partial_h.epoch),[1,2])
            self.assertEqual(list(resumed_h.epoch),[1,2,3,4])
            np.testing.assert_allclose(full_h.drop(columns="elapsed_seconds"),
                                       resumed_h.drop(columns="elapsed_seconds"))
            self.assertEqual(full_best.best_epoch,resumed_best.best_epoch)
            for key,value in full.model.state_dict().items():
                torch.testing.assert_close(value,resumed.model.state_dict()[key])
            with self.assertRaises(ValueError):
                build(root/"resume.pt",resume=True,identity="different")
            with self.assertRaises(FileNotFoundError):
                build(root/"missing.pt",resume=True)


class AuditRegressionTests(unittest.TestCase):
    def test_order_and_content_affect_data_identity(self):
        from python_modules.core.checkpoint import array_identity

        values = np.array([1, 2, 3], dtype=np.int32)
        self.assertEqual(array_identity(values), array_identity(values.copy()))
        self.assertNotEqual(array_identity(values), array_identity(values[::-1]))
        self.assertNotEqual(array_identity(values), array_identity(values.astype(np.float32)))

    def test_fresh_run_archives_latest_without_replacing_previous(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from python_modules.core.checkpoint import archive_previous_latest

        with TemporaryDirectory() as directory:
            latest = Path(directory) / "model.latest.pt"
            for contents in ("first", "second"):
                latest.write_text(contents)
                archive_previous_latest(latest)
                self.assertFalse(latest.exists())
            self.assertEqual(
                sorted(path.read_text() for path in latest.parent.glob("*.previous")),
                ["first", "second"],
            )

    def test_override_precedence(self):
        from python_modules.core.training_config import experiment_options

        defaults = {"epochs": 4, "batch_size": 8}
        overrides = {"radial": {"epochs": 12}}
        self.assertEqual(
            experiment_options(defaults, overrides, "radial", epochs=5),
            {"epochs": 12, "batch_size": 8},
        )
        self.assertEqual(defaults["epochs"], 4)


    def test_resumed_epoch_session_restores_optimizer_step_and_callback_counters(self):
        import tempfile
        from pathlib import Path
        import torch
        from python_modules.core.epoch_session import EpochSession

        def build(path, *, total, resume=False, source=None):
            model = torch.nn.Linear(1, 1)
            optimizer = torch.optim.Adam(model.parameters(), lr=.1)
            session = EpochSession(
                model, optimizer, np.random.default_rng(12), path, {"fixture": 1},
                monitor="val_loss", mode="min", log_keys={"val_loss"},
                resume=resume, resume_from=source, early_stopping={"patience": 3},
                reduce_lr={"patience": 0, "factor": .5}, keep=2, verbose=False,
                scaler=torch.amp.GradScaler("cuda", enabled=False),
            )
            for epoch in session.epochs(total):
                optimizer.zero_grad()
                model(torch.ones(1, 1)).square().mean().backward()
                optimizer.step()
                session.record({"epoch": epoch, "val_loss": float(epoch)}, total)
            session.finish()
            return session

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "initial.pt"
            copied = Path(directory) / "continued.pt"
            previous = build(source, total=2)
            frozen_payload = source.read_bytes()
            resumed = build(copied, total=4, resume=True, source=source)
            self.assertEqual(previous.global_step, 2)
            self.assertEqual(resumed.global_step, 4)
            self.assertEqual([r["epoch"] for r in resumed.history], [1, 2, 3, 4])
            self.assertEqual(resumed.best.best_epoch, 1)
            self.assertTrue(resumed.stop_training)
            self.assertAlmostEqual(resumed.optimizer.param_groups[0]["lr"], .0125)
            self.assertEqual(source.read_bytes(), frozen_payload)
            self.assertTrue(copied.exists())

    def test_malformed_checkpoint_and_configuration_are_rejected(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from python_modules.core.checkpoint import read_training_state, atomic_torch_save
        from python_modules.core.training_config import selection_options

        with TemporaryDirectory() as d:
            path = Path(d) / "broken.latest.pt"
            path.write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "Cannot resume trusted checkpoint"):
                read_training_state(path, "test")
            atomic_torch_save({"version": 1, "signature": "test", "epoch": 2,
                               "history": [{"epoch": 1}, {"epoch": 3}]}, path)
            with self.assertRaisesRegex(ValueError, "not contiguous"):
                read_training_state(path, "test")
        with self.assertRaisesRegex(ValueError, "Validation monitor"):
            selection_options({"monitor": "test_accuracy"}, "val_loss", "min", {"val_loss"})

    def test_preview_indices_use_a_local_generator(self):
        from python_modules.core.training_config import preview_examples
        import random

        state = random.getstate()
        options = {"preview_count": 3, "preview_seed": 901}
        first, _ = preview_examples(8, options, None)
        second, _ = preview_examples(8, options, None)
        self.assertEqual(first, second)
        self.assertEqual(len(set(first)), 3)
        self.assertEqual(random.getstate(), state)
        self.assertEqual(preview_examples(8, {"preview_every": 0}, None), ([], None))


if __name__ == "__main__":
    unittest.main()
