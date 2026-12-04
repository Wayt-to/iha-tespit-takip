---
name: senkron
description: Git senkron kontrolü. Origin'i çeker, main'deki yenilikleri kendi branch'ine birleştirir, kendi commit edilmemiş işini kaydeder, diğer ekip üyelerinin ilerlemesini ve sana açılan Issue'ları raporlar. Düzenli kullanım için /loop 30m /senkron.
---

# /senkron — Ekip senkronu

1. `bash scripts/git_durum.sh` çalıştır ve oku.
2. **main'de yeni commit varsa:**
   - Commit edilmemiş kendi değişikliklerin varsa önce onları commit et (sadece kendi dosyaların, AGENTS.md §2).
   - `git merge origin/main`. Çakışma kendi dosyandaysa çöz; başkasının dosyasındaysa `git checkout --theirs <dosya>`.
   - Merge `AGENTS.md`, kendi `ekip/.../AGENT.md`'ni ya da `.claude/agents/`'ı değiştirdiyse **yeniden oku** ve değişikliği kullanıcıya özetle.
   - `requirements.txt` değiştiyse `bash scripts/setup_env.sh`.
3. **Push edilmemiş commit varsa** `git push`.
4. **Diğer kişilerin ilerlemesi:** senin beklediğin bir çıktı geldi mi?
   - Kişi 2 ve `data/data.yaml`: `git show origin/main:data/data.yaml` ya da `git show origin/veri:data/data.yaml`
   - Kişi 3 ve `best.pt`: `models/weights/best.pt` var mı? Yoksa kullanıcıya Drive'dan indirmesini hatırlat.
   - Kişi 3 ve videolar: `data/videos/*.mp4` var mı?
5. **Sana açılmış yeni Issue ya da PR yorumu** varsa (`gh issue list -l <etiketin>`, `gh pr view --comments`) görev listene ekle.
6. Kullanıcıya en fazla 5 satır rapor ver: *güncel mi, ne merge edildi, kim ne bitirdi, bekleyen ne, senden ne gerekiyor*. Değişiklik yoksa tek satır: "✓ Senkron, yenilik yok".
7. Çalışma ortasındaysan kaldığın göreve devam et.
