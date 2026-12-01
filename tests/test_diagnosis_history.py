import tempfile
import unittest
from pathlib import Path

from modules.diagnosis import build_diagnosis
from modules.machine_history import MachineHistoryStore


class DiagnosisHistoryTests(unittest.TestCase):
    def test_diagnosis_is_cautious(self):
        result = build_diagnosis({"rms_energy": .4, "spectral_centroid_hz": 6000, "spectral_bandwidth_hz": 3000}, {"status": "ANOMALY", "is_anomaly": True, "anomaly_score": .3})
        self.assertEqual(result["severity"], "High")
        self.assertIn("not a certified diagnosis", result["disclaimer"])

    def test_machine_and_analysis_persist(self):
        with tempfile.TemporaryDirectory() as folder:
            store = MachineHistoryStore(Path(folder) / "history.db")
            store.upsert_machine("MTR-01", {"name": "Motor 01", "machine_type": "Motor"})
            analysis_id = store.record_analysis("MTR-01", {"status": "NORMAL"}, {"severity": "Low"})
            store.add_feedback(analysis_id, "useful")
            self.assertEqual(len(store.list_machines()), 1)
            self.assertEqual(store.recent_analyses()[0]["feedback"], "useful")
            store.close()


if __name__ == "__main__":
    unittest.main()
