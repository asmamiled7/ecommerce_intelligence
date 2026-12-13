"""Prépare les données puis entraîne les 4 parties."""
import subprocess
import sys
from pathlib import Path

for script in ["preparation.py", "livraison.py", "satisfaction.py",
               "ventes.py", "produits.py"]:
    print(f"\n##### {script}", flush=True)
    subprocess.run([sys.executable, script], cwd=Path(__file__).parent, check=True)
print("\nTerminé. Lancez maintenant : python app.py")
