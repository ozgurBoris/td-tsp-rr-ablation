# [SANITIZED SLURM TEMPLATE — replace <ACCOUNT>, <PARTITION>, <PROJECT_DIR>, <VENV_DIR>]
# ortam_uhem.sh - UHeM tarafi ortam (setup ve butun .sb dosyalari bunu okur). ENV yolu yalniz burada.
UHEM_DIR=<PROJECT_DIR>
VENV=<VENV_DIR>
module purge
ml Python/Python-3.11.6-openmpi-4.1.6-gcc-11.4.0      # GPU'suz is: cuda modulu yuklenmez
export PYTHONNOUSERSITE=1                              # ~/.local paketleri karismasin
export LD_LIBRARY_PATH=$(dirname $(dirname $(which python3)))/lib:$LD_LIBRARY_PATH   # libpython yamasi
# Kod paralelligi kendisi yapiyor (--workers). Kutuphanelerin ayrica is parcacigi acmasini engelle:
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYTHONUNBUFFERED=1

venv_ac () { source "$VENV/bin/activate" || { echo "HATA: $VENV yok. Once: bash setup_uhem_tdtsp.sh"; exit 1; }; }

# is_hazirla <asama> <beklenen_cikti.csv> : 
#  - klasor calisma/<asama>_c<cekirdek>; beklenen cikti varsa SKIP (ayni komut yeniden verilebilir)
#  - kodun OSF'deki dondurulmus surum oldugunu SHA ile dogrular, degilse durur
#  - donanimi donanim.txt'ye yazar
is_hazirla () {
  venv_ac
  C=${SLURM_CPUS_PER_TASK:-$(nproc --all)}
  IS_DIR=$UHEM_DIR/calisma/${1}_c${C}
  if [ -f "$IS_DIR/$2" ]; then echo "SKIP: $IS_DIR/$2 zaten var (yeniden kosmak icin klasoru yeniden adlandir)"; exit 0; fi
  (cd $UHEM_DIR/code && sha256sum -c --quiet SHA256SUMS.txt) || { echo "HATA: kod/veri gonderilenle ayni degil"; exit 1; }
  grep -q 61b0780c $UHEM_DIR/code/SHA256SUMS.txt || { echo "HATA: LA betigi OSF surumu degil"; exit 1; }
  mkdir -p "$IS_DIR"
  cp -r $UHEM_DIR/code/td_rr_v2*.py $UHEM_DIR/instances "$IS_DIR/"
  export NUMBA_CACHE_DIR=$IS_DIR/numba_cache
  {
    echo "is: $1  job: ${SLURM_JOB_ID:-}  dugum: $(hostname)  tarih: $(date -Is)"
    echo "kuyruk: ${SLURM_JOB_PARTITION:-}  istenen cekirdek: $C  ise ayrilan (affinity): $(python3 -c 'import os;print(len(os.sched_getaffinity(0)))')  dugum toplam: $(nproc --all)"
    lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket|MHz'
    free -g | head -2
    python3 --version
    python3 -c "import numpy,scipy,numba,pandas;print('numpy',numpy.__version__,'scipy',scipy.__version__,'numba',numba.__version__,'pandas',pandas.__version__)"
    (cd $UHEM_DIR/code && sha256sum td_rr_v2*.py)
  } > "$IS_DIR/donanim.txt" 2>&1
  cat "$IS_DIR/donanim.txt"
  cd "$IS_DIR"
  W=$C
}
