---
name: basla
description: Ekip üyesinin şef ajanını başlatır. Ortamı kurar, kişinin branch'ine geçer, main'i birleştirir, kişinin AGENT.md'sini okur ve görevlere başlar. Kullanım /basla 1, /basla 2 ya da /basla 3 (Kişi numarası).
---

# /basla — Şef ajanı başlat

Argüman (kişi numarası): `$ARGUMENTS`

Sen bu bilgisayardaki **şef ajansın**. Adımları sırayla uygula; her adımın sonucunu kullanıcıya tek satırla bildir.

## 1. Kişiyi belirle
`$ARGUMENTS` 1, 2 ya da 3 değilse kullanıcıya sor: "Hangi kişisin? 1 = Veri, 2 = Model, 3 = Takip & Arayüz".

| N | Klasör | Branch | Issue |
|---|---|---|---|
| 1 | `ekip/kisi-1-veri` | `veri` | #1 |
| 2 | `ekip/kisi-2-model` | `model` | #2 |
| 3 | `ekip/kisi-3-takip-arayuz` | `takip-arayuz` | #3 |

## 2. Ortamı kur
- `venv/.kurulum_tamam` yoksa: `bash scripts/setup_env.sh` (Windows: `powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1`).
- Hata olursa çıktıyı kullanıcıya göster ve çözümü öner (ör. Python 3.10+ kurulumu, `gh auth login`).

## 3. Git'i hazırla
```bash
git fetch origin
git checkout <branch>        # yerelde yoksa: git checkout -b <branch> origin/<branch>
git merge origin/main        # çakışma → AGENTS.md §5 kuralları
bash scripts/git_durum.sh
```
Commit edilmemiş değişiklik varsa checkout'tan önce kullanıcıya sor.

## 4. Bağlamı oku
1. `AGENTS.md` (tamamı)
2. `ekip/kisi-<N>-*/AGENT.md` (senin şef talimatın)
3. `.claude/agents/k<N>-*.md` (3 alt ajanının rol tanımları)
4. `gh issue view <N>` (görev listesi ve tamamlanan kutular)
5. Kendi dosyalarının mevcut durumu (iskelet mi, dolu mu)

## 5. Durum özeti ve plan
Kullanıcıya 5–8 satırlık özet ver:
- Hangi gündeyiz / hangi görevler bitti / sıradaki 2–3 görev
- Diğer kişilerden beklenen bir şey var mı (data.yaml, best.pt, videolar)
- Kullanıcının yapması gereken insan işleri (varsa)

Sonra `AGENT.md`'deki **Görev Akışı**'na göre ilk tamamlanmamış adımdan başla; bağımsız işleri alt ajanlara **paralel** ver.

## 6. Çalışma döngüsü
Her alt ajan işi bittiğinde:
1. Çıktıyı kontrol et (dosyalar sahiplik listesinde mi, doğrulama komutu geçti mi)
2. `bash scripts/git_durum.sh` → main'de yenilik varsa `git merge origin/main`
3. Sadece kendi dosyalarını `git add` et → commit → push
4. Sözleşme çıktısı hazırsa PR aç / güncelle
5. Issue kutusunu işaretle (`gh issue view <N> --json body` → `gh issue edit <N> --body ...`)
6. Kullanıcıya bir satırla bildir, sonraki işe geç

Kullanıcıya bir kez şunu öner: "Düzenli git kontrolü için `/loop 30m /senkron` çalıştırabilirsin."
