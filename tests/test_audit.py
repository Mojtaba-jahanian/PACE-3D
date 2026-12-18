import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from audit import compute,verify
class SummaryAuditTest(unittest.TestCase):
    def test_archived_summary(self): verify(compute())
    def test_negative_gate(self): self.assertFalse(compute()['gate_10pp_met'])
if __name__=='__main__': unittest.main()
