"""Regression checks for the study's model and evaluation contracts."""
from pathlib import Path
import sys,unittest
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"python_modules"),str(ROOT/"temporal_and_longitudinal_medical_imaging"/"code"/"src")]
from temporal_models import build_model
from video_sequence import VideoPhaseModel, check_causality, load_phase_run
from gaze_video import GazePhaseModel
from temporal_core import require_development_groups, select_metrics
from tempfile import TemporaryDirectory

class ConfigTests(unittest.TestCase):
    def test_development_group_splits(self):
        require_development_groups([("a", "train"), ("a", "train"), ("b", "val")], "Procedure")
        with self.assertRaisesRegex(ValueError, "multiple partitions"):
            require_development_groups([("a", "train"), ("b", "val"), ("a", "test")], "Procedure")
        with self.assertRaisesRegex(ValueError, "both contain observations"):
            require_development_groups([("a", "train")], "Procedure")

    def test_configured_regressor(self):
        m=build_model("cnn_gru",channels=(8,16),recurrent_layers=2,dropout=.1)
        self.assertEqual(tuple(m(torch.zeros(2,16,1,32,32)).shape),(2,))
    def test_causal_norm_guard(self):
        with self.assertRaises(ValueError):VideoPhaseModel("gru",normalization="batch")
        with self.assertRaises(ValueError):GazePhaseModel(normalization="batch")
    def test_configured_attention(self):
        m=VideoPhaseModel("attention",channels=(8,16),attention_heads=2,attention_layers=1)
        x=torch.rand(1,8,1,24,24);v=torch.ones(1,8,dtype=torch.bool);t=torch.arange(8).float()[None]
        self.assertLess(check_causality(m,x,v,t,4),1e-5)
    def test_required_metric(self):
        self.assertEqual(select_metrics({"metrics":["rmse_pp"]},("mae_pp","rmse_pp"),"mae_pp"),["mae_pp","rmse_pp"])

    def test_saved_phase_run_requires_the_same_archive_and_identifies_resume(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "03_gru_causal.pt"
            state = {"run_context": {"source_id": "original"}, "run_id": "run-1", "epoch": 1,
                     "history": [{"epoch": 1}]}
            torch.save(state, path)
            _, first_id = load_phase_run(path, "original")
            with self.assertRaisesRegex(ValueError, "current Stage 01 sequence archive"):
                load_phase_run(path, "changed")
            state["history"].append({"epoch": 2})
            torch.save(state, path)
            _, resized_id = load_phase_run(path, "original")
            self.assertNotEqual(first_id, resized_id)
