"""CPU checks for the portable CNN and summary; optional patched checkout checks."""
import unittest
import contextlib
import io
from pathlib import Path
import sys
import tempfile

import torch
from torch import nn


def check_models(CNN, conv_feature_layers, model_summary):
    torch.manual_seed(17)
    old = nn.Sequential(*conv_feature_layers(3, (32, 64, 128), kernel_size=3,
        stride=1, padding=1, activation="relu", normalization="batch",
        pooling="max", pool_after={0, 1}), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Dropout(.2), nn.Linear(128, 9))
    torch.manual_seed(17)
    default = CNN(3, 9)
    assert repr(old) == repr(default)
    assert list(old.state_dict()) == list(default.state_dict())
    assert all(torch.equal(v, default.state_dict()[k]) for k, v in old.state_dict().items())
    print("Legacy default architecture and seeded parameters: PASS")
    for dim, shape in [(1, (2, 2, 32)), (2, (2, 2, 16, 16)), (3, (2, 2, 8, 12, 12))]:
        model = CNN(2, 4, dimensions=dim, filters=[8, 16, 32], kernel_size=[3, 5, 3],
            activation=["relu", "gelu", "silu"], normalization=["batch", None, "group"],
            norm_groups=[1, 1, 4], pooling=["max", "avg", None], stage_dropout=[.1, .2, .3],
            head_dropout=.1, dense_units=[16, 8], dense_dropout=[.2, .1])
        x = torch.randn(shape)
        out = model(x)
        assert out.shape == (2, 4)
        out.square().mean().backward()
        assert any(p.grad is not None for p in model.parameters())
        rates = [layer.p for layer in model if isinstance(layer, (nn.Dropout1d, nn.Dropout2d, nn.Dropout3d))]
        assert rates == [.1, .2, .3]
        state = {k: v.clone() for k, v in model.state_dict().items()}
        modes = [m.training for m in model.modules()]
        rng = torch.random.get_rng_state().clone()
        summary = model_summary(model, (1, *shape[1:]), display=False)
        assert summary.attrs["total_parameters"] == sum(p.numel() for p in model.parameters())
        assert modes == [m.training for m in model.modules()]
        assert torch.equal(torch.random.get_rng_state(), rng)
        assert all(torch.equal(v, model.state_dict()[k]) for k, v in state.items())
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save({"config": model.cnn_configuration, "weights": state}, path)
            saved = torch.load(path, weights_only=True)
            restored = CNN(**saved["config"]).eval()
            restored.load_state_dict(saved["weights"])
            with torch.no_grad():
                assert torch.equal(model.eval()(x), restored(x))
        print(f"CNN {dim}D: forward, backward, layer dropout, summary, round-trip PASS")
    for kw in [dict(dimensions=4), dict(stage_dropout=[.1,.2]), dict(groups=[2,7,1]),
               dict(padding="same",stride=2), dict(pooling=["max","bad",None]),
               dict(dense_units=[0]), dict(stage_dropout=1.0)]:
        try:
            CNN(3, 9, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(kw)
    print("Invalid configurations: PASS")


def check_trainer():
    from torch.utils.data import DataLoader, TensorDataset
    from python_modules.core.trainer import Trainer
    from python_modules.core.callbacks import ModelCheckpoint, PredictionVisualizer
    from python_modules.core.history import plot_history
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    torch.manual_seed(1)
    model = nn.Linear(2, 2)
    loader = DataLoader(TensorDataset(torch.randn(8,2), torch.tensor([0,1]*4)),batch_size=4)
    preview_epochs = []
    metrics = {"accuracy": lambda y,z: (y == z.argmax(1)).mean(),
               "custom_metric": lambda y,z: float(z.mean())}
    trainer = Trainer(model=model, loss=nn.CrossEntropyLoss(),
        optimizer=torch.optim.AdamW(model.parameters()), metrics=metrics,
        callbacks=[ModelCheckpoint("val_accuracy"), PredictionVisualizer(
            lambda m,e: preview_epochs.append(e), every_n_epochs=2,
            last_epoch=5, include_intermediate=True)], device="cpu")
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        history = trainer.fit(loader,loader,epochs=5,display_every=2,verbose=1)
    logged = [line for line in capture.getvalue().splitlines() if line.startswith("Epoch ")]
    assert [int(line.split()[1].split('/')[0]) for line in logged] == [1,2,4,5]
    assert list(history.epoch) == list(range(1,6))
    assert "train_custom_metric" in history and "val_custom_metric" in history
    assert preview_epochs == [1,2,4,5]
    assert "custom_metric" in trainer.evaluate(loader)
    assert trainer.predict(loader).shape == (8,2)
    figure = plot_history(history, metrics=["loss","custom_metric"], show_best_epoch=True, best_epoch=2)
    assert len([ax for ax in figure.axes if ax.get_visible()])==2
    plt.close(figure)
    print("Patched Trainer, callback cadence, dynamic metric history and plot: PASS")


class ReusableCNNTests(unittest.TestCase):
    def test_dimensions_and_legacy_compatibility(self):
        from python_modules.models.cnn import CNN, conv_feature_layers
        from python_modules.core.model_summary import model_summary
        check_models(CNN, conv_feature_layers, model_summary)

    def test_reporting_and_dynamic_metrics(self):
        check_trainer()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    torch.set_num_threads(2)
    unittest.main()
