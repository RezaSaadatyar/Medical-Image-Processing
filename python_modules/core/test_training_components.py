"""Offline unit checks for the first shared training components."""
import importlib.util
import unittest
import numpy as np
import matplotlib
matplotlib.use("Agg")
from python_modules.metrics.classification import classification_metrics
from python_modules.core.history import plot_history
from python_modules.core.classification_visualization import plot_classification_predictions
from python_modules.core.callbacks import EarlyStopping, ModelCheckpoint
from types import SimpleNamespace


class ComponentTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
