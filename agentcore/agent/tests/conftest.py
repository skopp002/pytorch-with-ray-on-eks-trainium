import os
import sys

AGENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(AGENT))
sys.path.insert(0, AGENT)
