#!/usr/bin/env bash
# Git senkron durumu raporu. Hiçbir şeyi değiştirmez (sadece fetch). Her zaman exit 0.
# Kullanım: bash scripts/git_durum.sh
cd "$(git rev-parse --show-toplevel 2>/dev/null)" || exit 0
echo "=== GIT DURUMU ($(date '+%H:%M')) ==="
if ! git fetch -q origin 2>/dev/null; then echo "git fetch başarısız (internet / yetki?)"; exit 0; fi
b=$(git branch --show-current)
echo "Aktif branch: $b"
behind=$(git rev-list --count HEAD..origin/main 2>/dev/null || echo 0)
if [ "${behind:-0}" -gt 0 ]; then
  echo "⚠️  main'de $behind yeni commit var → 'git merge origin/main' yapılmalı:"
  git log --oneline HEAD..origin/main | head -10
else
  echo "✓ main ile güncel"
fi
if git rev-parse -q --verify "origin/$b" >/dev/null 2>&1; then
  set -- $(git rev-list --left-right --count "HEAD...origin/$b")
  [ "$1" -gt 0 ] && echo "⚠️  push edilmemiş $1 commit var"
  [ "$2" -gt 0 ] && echo "⚠️  origin/$b'de çekilmemiş $2 commit var → 'git pull'"
fi
[ -n "$(git status --porcelain)" ] && echo "⚠️  commit edilmemiş değişiklikler var"
echo "--- Diğer branch'lerdeki son işler ---"
for x in veri model takip-arayuz; do
  git rev-parse -q --verify "origin/$x" >/dev/null 2>&1 && echo "$x: $(git log -1 --format='%cr — %s' "origin/$x")"
done
if command -v gh >/dev/null 2>&1; then
  echo "--- Açık PR'lar ---";   gh pr list --limit 5 2>/dev/null || true
  echo "--- Açık Issue'lar ---"; gh issue list --limit 10 2>/dev/null || true
fi
[ -f venv/.kurulum_tamam ] || echo "⚠️  ORTAM KURULU DEĞİL → bash scripts/setup_env.sh"
exit 0
