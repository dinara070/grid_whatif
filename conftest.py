import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
os.environ["GRID_CONFIG"] = os.path.join(os.path.dirname(__file__), "tests", "_no_network.json")   # тести - на базовій мережі
