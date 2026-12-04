#!/usr/bin/env bash
# Ortamı kurar: venv + paketler + klasörler. Tekrar çalıştırmak güvenlidir.
# Kullanım: bash scripts/setup_env.sh
cd "$(dirname "$0")/.." || exit 1

PY=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "HATA: Python bulunamadı. https://www.python.org adresinden 3.10+ kurun."; exit 1; }
echo "Python: $($PY --version)"
$PY -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' || echo "UYARI: Python 3.10+ önerilir (Mac: brew install python@3.11). Devam ediliyor."

[ -d venv ] || $PY -m venv venv || exit 1
# shellcheck disable=SC1091
source venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt || { echo "HATA: paket kurulumu başarısız"; exit 1; }

mkdir -p data/videos models/weights results/metrics results/figures results/videos
[ -f .env ] || printf 'ROBOFLOW_API_KEY=\n' > .env

python - <<'PY'
import torch, ultralytics
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"ultralytics {ultralytics.__version__} | torch {torch.__version__} | cihaz: {dev}")
PY

if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  echo "gh: giriş yapılmış"
else
  echo "UYARI: GitHub CLI yok ya da giriş yapılmamış → 'brew install gh' ve 'gh auth login'"
fi
date > venv/.kurulum_tamam
echo "KURULUM TAMAM. Aktifleştirmek için: source venv/bin/activate"
