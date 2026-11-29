"""Genera los recursos visuales del README desde la app real (Streamlit + Playwright) en docs/assets/readme/.

Uso: python scripts/readme_assets.py        (o `make readme-assets`; requiere node + playwright)
Pasos: archivos de prueba en formato oficial → app en un puerto libre → capturas de la Línea A (tests/e2e/guia_visual.js)
y de la página multilínea (tests/e2e/readme_assets.js) → copia con nombres estables, GIF por hora y reducción de tamaño.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "readme"
MAX_BYTES = 1_500_000  # por encima, la imagen se reduce a paleta de 256 colores
LINEA_A = {"01_vista_general_anomalia.png": "01_linea_a_veredicto.png", "02_graficas_hora_y_tendencia.png": "02_linea_a_horas_tendencia.png",
           "03_dia_normal.png": "03_linea_a_dia_normal.png", "04_efecto_de_medicion_elecciones.png": "04_linea_a_efecto_medicion.png",
           "05_carga_de_archivo.png": "05_carga_archivo.png", "07_problema_de_datos.png": "06_problema_datos.png"}
RED = {"red_dia.png": "07_red_dia.png", "pronostico.png": "09_pronostico.png", "catalogo.png": "10_catalogo.png",
       "movil_red.png": "11_movil_red.png"}
INVESTIGACION = (ROOT / "pages" / "3_Investigacion_modelos.py").exists()
if INVESTIGACION:
    RED["investigacion.png"] = "12_investigacion_modelos.png"


def _port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _save_png(src: Path, dst: Path):
    im = Image.open(src)
    im.save(dst, optimize=True)
    if dst.stat().st_size > MAX_BYTES:
        im.convert("RGB").quantize(256).save(dst, optimize=True)


def _gif(frames_dir: Path, dst: Path, width=900, ms=700):
    frames = []
    for f in sorted(frames_dir.glob("hora_*.png")):
        im = Image.open(f).convert("RGB")
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
        frames.append(im.quantize(128))
    frames[0].save(dst, save_all=True, append_images=frames[1:], duration=ms, loop=0, optimize=True)


def main():
    node = shutil.which("node")
    if not node:
        raise SystemExit("Se necesita node con playwright")
    env = dict(os.environ, NODE_PATH=subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip())
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        subprocess.run([sys.executable, str(ROOT / "tests/e2e/make_ux_fixtures.py"), str(tmp / "fx")], check=True)
        port = _port()
        srv = subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless", "true",
                                "--server.port", str(port), "--browser.gatherUsageStats", "false"], cwd=ROOT,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(90):
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=1).close(); break
                except OSError:
                    time.sleep(1)
            url = f"http://127.0.0.1:{port}"
            subprocess.run([node, str(ROOT / "tests/e2e/guia_visual.js"), url, str(tmp / "fx"), str(tmp / "a")], env=env, check=True, timeout=900)
            extra = ["--investigacion"] if INVESTIGACION else []
            subprocess.run([node, str(ROOT / "tests/e2e/readme_assets.js"), url, str(tmp / "red"), *extra], env=env, check=True, timeout=900)
        finally:
            srv.terminate(); srv.wait(timeout=30)
        OUT.mkdir(parents=True, exist_ok=True)
        for src, dst in [*((tmp / "a" / k, v) for k, v in LINEA_A.items()), *((tmp / "red" / k, v) for k, v in RED.items())]:
            _save_png(src, OUT / dst)
        _gif(tmp / "red" / "frames", OUT / "08_red_por_hora.gif")
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:34s} {f.stat().st_size / 1e6:5.2f} MB")


if __name__ == "__main__":
    main()
