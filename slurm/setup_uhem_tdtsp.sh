#!/bin/bash
# [SANITIZED SLURM TEMPLATE — replace <ACCOUNT>, <PARTITION>, <PROJECT_DIR>, <VENV_DIR>]
# ============================================================================
# setup_uhem_tdtsp.sh - UHeM GIRIS DUGUMUNDE bir kez calistirilir:
#   cd <PROJECT_DIR> && bash setup_uhem_tdtsp.sh
# Yapar: venv kurar (numpy, scipy, numba, pandas), LA zip'ini olusturur,
# kodun import edildigini ve SHA ozetlerini kontrol eder. 5-10 dk.
# ============================================================================
set -e
cd "$(dirname "$0")"
source <PROJECT_DIR>/slurm/ortam_uhem.sh
mkdir -p logs calisma

echo ">> 1/4 Python ortami: $VENV"
if [ ! -f "$VENV/bin/activate" ]; then
  python3 -m venv "$VENV"
  source "$VENV/bin/activate"
  pip install --upgrade pip -q
  pip install numpy scipy numba pandas -q
else
  echo "   zaten var, atlandi"
fi
venv_ac
python3 -c "import numpy,scipy,numba,pandas;print('   numpy',numpy.__version__,'| scipy',scipy.__version__,'| numba',numba.__version__,'| pandas',pandas.__version__)"

echo ">> 2/4 Gonderilen dosyalarin butunlugu"
(cd "$UHEM_DIR" && sha256sum -c --quiet SHA256SUMS.txt && echo "   kod/veri OK")

echo ">> 3/4 LA zip'i (betik --osm-zip ile zip istiyor)"
if [ -f data/gis_osm_roads_free_1.shp ] && [ ! -f data/socal_roads_only.zip ]; then
  (cd veri && python3 -m zipfile -c socal_roads_only.zip gis_osm_roads_free_1.cpg gis_osm_roads_free_1.dbf gis_osm_roads_free_1.prj gis_osm_roads_free_1.shp gis_osm_roads_free_1.shx)
fi
ls -lh data/socal_roads_only.zip 2>/dev/null || echo "   (LA verisi yok; yalniz Istanbul isleri calisir)"

echo ">> 4/4 Kod import ve SHA kontrolu (LA betiginin kendi denetimi)"
(cd kod && python3 td_rr_v2_la_out_of_sample.py --verify-syntax-only | tail -25)
{ date -Is; hostname; pip freeze; } > kurulum_bilgisi.txt

echo
echo "Kurulum tamam. CPU kuyrugunu gor:"
echo "   sinfo -p <PARTITION> -o \"%P %a %l %D %c %m %N\"     (kuyruk, durum, sure siniri, dugum, cekirdek, bellek)"
echo "   # Optional: inspect cluster queue availability via sinfo"
echo "Sonra duman testi:                 sbatch Run_duman.sb"
