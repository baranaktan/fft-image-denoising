# -*- coding: utf-8 -*-

import numpy as np
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import cv2
import os


# Çalışma dizini
work_dir = os.path.dirname(os.path.abspath(__file__))
if not work_dir:
    work_dir = "."

output_dir = os.path.join(work_dir, "output")
os.makedirs(output_dir, exist_ok=True)

# Görüntüyü oku 
img_path = os.path.join(work_dir, "noisy_image.png")
img_buf = np.fromfile(img_path, dtype=np.uint8)
img_raw = cv2.imdecode(img_buf, cv2.IMREAD_UNCHANGED)

if img_raw is None:
    raise FileNotFoundError(f"Görüntü bulunamadı: {img_path}")

# Kanal bilgisi ve gri seviyeye dönüştürme
if len(img_raw.shape) == 3:
    gray = cv2.cvtColor(img_raw, cv2.COLOR_BGR2GRAY)
    channel_info = f"Renkli (BGR), {img_raw.shape[2]} kanal → Gri seviyeye dönüştürüldü"
elif len(img_raw.shape) == 2:
    gray = img_raw.copy()
    channel_info = "Zaten gri seviye (tek kanal)"
else:
    raise ValueError(f"Beklenmeyen görüntü boyutu: {img_raw.shape}")



# Gürültülü görüntüyü göster ve kaydet
fig, ax = plt.subplots(1, 1, figsize=(6, 6))
ax.imshow(gray, cmap='gray', vmin=0, vmax=255)
ax.set_title('Gürültülü Görüntü (noisy_image.png)', fontsize=12, fontweight='bold')
ax.set_xlabel(f'Boyut: {gray.shape[1]}x{gray.shape[0]} | Piksel Aralığı: [{gray.min()}, {gray.max()}]')
ax.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "01_gurultulu_goruntu.png"), dpi=150, bbox_inches='tight')
plt.close()



# 2B Fourier Donusumu ve Spektrum Gorsellestirme

# 2D DFT hesapla
F = np.fft.fft2(gray.astype(np.float64))

# DC bileseni merkeze tasi 
F_shifted = np.fft.fftshift(F)

# Genlik spektrumu: |F(u,v)|
magnitude = np.abs(F_shifted)

# Logaritmik genlik spektrumu: M(u,v) = log(1 + |F(u,v)|)
log_magnitude = np.log(1 + magnitude)



# Fourier genlik spektrumu
fig, ax = plt.subplots(1, 1, figsize=(6, 6))
im = ax.imshow(magnitude, cmap='gray')
ax.set_title('Fourier Genlik Spektrumu |F(u,v)|', fontsize=12, fontweight='bold')
ax.set_xlabel('Frekans (u)')
ax.set_ylabel('Frekans (v)')
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "02a_genlik_spektrumu.png"), dpi=150, bbox_inches='tight')
plt.close()

# Logaritmik genlik spektrumu
fig, ax = plt.subplots(1, 1, figsize=(6, 6))
im = ax.imshow(log_magnitude, cmap='gray')
ax.set_title('Logaritmik Genlik Spektrumu M(u,v) = log(1+|F(u,v)|)', fontsize=11, fontweight='bold')
ax.set_xlabel('Frekans (u)')
ax.set_ylabel('Frekans (v)')
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "02b_log_genlik_spektrumu.png"), dpi=150, bbox_inches='tight')
plt.close()


# Gurultu Frekanslarinin Belirlenmesi (Pik Tespiti)

rows, cols = gray.shape
crow, ccol = rows // 2, cols // 2  # Merkez (DC bileseni) koordinatlari



# DC bolgesini maskelemek icin merkez cevresinde belirli yaricapi sifirla
# Boylece DC pikini gurultu olarak algilamayiz
dc_mask_radius = 15  # DC bolgesini haric tutmak icin yaricap

# Logaritmik spektrumun bir kopyasini olustur ve DC bolgesini sifirla
log_mag_masked = log_magnitude.copy()
for i in range(rows):
    for j in range(cols):
        if np.sqrt((i - crow)**2 + (j - ccol)**2) <= dc_mask_radius:
            log_mag_masked[i, j] = 0

# Esik degeri ortalama + k * standart sapma
# DC maskelenmis spektrum uzerinden hesapla
nonzero_vals = log_mag_masked[log_mag_masked > 0]
threshold = nonzero_vals.mean() + 4.0 * nonzero_vals.std()



# Esik ustu pikselleri bul
peak_mask = log_mag_masked > threshold
peak_coords = np.argwhere(peak_mask)  # (satir, sutun) koordinatlari



# Pikleri kumeleme: birbirine yakin pikselleri grupla
# Her pik bolgesinde en parlak noktayi sec
from scipy import ndimage

# Esik ustu bolgeleri etiketle
labeled, num_features = ndimage.label(peak_mask)


# Her bolgede en buyuk degere sahip noktayi bul
peaks = []
for label_id in range(1, num_features + 1):
    region_mask = (labeled == label_id)
    region_vals = log_mag_masked * region_mask
    max_idx = np.unravel_index(np.argmax(region_vals), region_vals.shape)
    peak_val = log_mag_masked[max_idx]
    # Merkeze gore konum
    rel_row = max_idx[0] - crow
    rel_col = max_idx[1] - ccol
    peaks.append({
        'row': max_idx[0],
        'col': max_idx[1],
        'rel_row': rel_row,
        'rel_col': rel_col,
        'value': peak_val,
        'magnitude': magnitude[max_idx]
    })

# Pikleri degerlerine gore sirala (en parlaktan en karanlaga)
peaks.sort(key=lambda p: p['value'], reverse=True)


# Pik noktalarini isaretlenmis spektrum 
fig, ax = plt.subplots(1, 1, figsize=(8, 8))
ax.imshow(log_magnitude, cmap='gray')
ax.set_title('Belirlenen Gurultu Frekanslari', fontsize=12, fontweight='bold')

# Pik noktalarini kirmizi daire ile isaretle
for i, p in enumerate(peaks):
    circle = plt.Circle((p['col'], p['row']), radius=8, fill=False,
                         edgecolor='red', linewidth=2)
    ax.add_patch(circle)
    ax.annotate(f"P{i+1}", (p['col']+10, p['row']-5),
                color='yellow', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7))

# Merkezi (DC) de isaretle
circle_dc = plt.Circle((ccol, crow), radius=dc_mask_radius, fill=False,
                        edgecolor='cyan', linewidth=1.5, linestyle='--')
ax.add_patch(circle_dc)
ax.annotate("DC", (ccol+dc_mask_radius+3, crow),
            color='cyan', fontsize=10, fontweight='bold')

ax.set_xlabel('Frekans (u)')
ax.set_ylabel('Frekans (v)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "03_gurultu_frekanslari.png"), dpi=150, bbox_inches='tight')
plt.close()


# Pikleri siniflandir: Gurultu vs Yapisal
# Dikey eksen (col == ccol, yani u=0) uzerindeki pikler dikdortgenin yatay kenarlarindan kaynaklanan yapisal bilesenlerdir.
# Gercek periyodik gurultu pikleri eksen disinda (off-axis) yer alir.

noise_peaks = []    # Gercek gurultu pikleri (diyagonal eksende)
struct_peaks = []   # Yapisal bilesenler (dikey eksen uzerinde)

axis_tolerance = 3  # Merkez eksenine +/- 3 piksel tolerans

for p in peaks:
    if abs(p['col'] - ccol) <= axis_tolerance:
        struct_peaks.append(p)
    else:
        noise_peaks.append(p)



# Gurultu vs yapisal pikleri farkli renklerle isaretle 
fig, ax = plt.subplots(1, 1, figsize=(8, 8))
ax.imshow(log_magnitude, cmap='gray')
ax.set_title('Belirlenen Gurultu Frekanslari (Siniflandirilmis)', fontsize=11, fontweight='bold')

# Gurultu piklerini kirmizi ile isaretle
for i, p in enumerate(noise_peaks):
    circle = plt.Circle((p['col'], p['row']), radius=8, fill=False,
                         edgecolor='red', linewidth=2.5)
    ax.add_patch(circle)
    ax.annotate(f"N{i+1}", (p['col']+10, p['row']-5),
                color='yellow', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='red', alpha=0.8))

# Yapisal pikleri yesil ile isaretle (korunacak)
for i, p in enumerate(struct_peaks):
    circle = plt.Circle((p['col'], p['row']), radius=8, fill=False,
                         edgecolor='lime', linewidth=2, linestyle='--')
    ax.add_patch(circle)
    ax.annotate(f"S{i+1}", (p['col']+10, p['row']-5),
                color='lime', fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='darkgreen', alpha=0.8))

# DC isareti
circle_dc = plt.Circle((ccol, crow), radius=dc_mask_radius, fill=False,
                        edgecolor='cyan', linewidth=1.5, linestyle='--')
ax.add_patch(circle_dc)
ax.annotate("DC", (ccol+dc_mask_radius+3, crow),
            color='cyan', fontsize=10, fontweight='bold')

# Lejant
ax.plot([], [], 'o', color='red', markersize=8, label='Gurultu (filtrelenecek)')
ax.plot([], [], 'o', color='lime', markersize=8, label='Yapisal (korunacak)')
ax.legend(loc='lower right', fontsize=10, facecolor='black', edgecolor='white',
          labelcolor='white')

ax.set_xlabel('Frekans (u)')
ax.set_ylabel('Frekans (v)')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "03_gurultu_frekanslari.png"), dpi=150, bbox_inches='tight')
plt.close()


# Frekans Alaninda Filtre Tasarimi ve Filtreleme(Sadece gurultu piklerini filtreliyoruz)

# Notch filtre maskesi olustur
# Baslangicta tum degerler 1 (tum frekanslari gecir)
H = np.ones((rows, cols), dtype=np.float64)

# Filtre yaricapi
notch_radius = 5  # piksel



# SADECE gurultu piklerinin cevresinde dairesel bolgeyi 0 yap
for p in noise_peaks:
    r_min = max(0, p['row'] - notch_radius - 1)
    r_max = min(rows, p['row'] + notch_radius + 2)
    c_min = max(0, p['col'] - notch_radius - 1)
    c_max = min(cols, p['col'] + notch_radius + 2)
    for i in range(r_min, r_max):
        for j in range(c_min, c_max):
            dist = np.sqrt((i - p['row'])**2 + (j - p['col'])**2)
            if dist <= notch_radius:
                H[i, j] = 0

# Filtreleme: G(u,v) = F(u,v) * H(u,v)
G = F_shifted * H

# Filtrelenmis genlik spektrumu (logaritmik)
filtered_magnitude = np.abs(G)
filtered_log_magnitude = np.log(1 + filtered_magnitude)

# Filtre maskesi
fig, ax = plt.subplots(1, 1, figsize=(7, 7))
im = ax.imshow(H, cmap='gray', vmin=0, vmax=1)
ax.set_title(f'Filtre Maskesi H(u,v) - Notch Filtre (r={notch_radius})', fontsize=12, fontweight='bold')
ax.set_xlabel('Frekans (u)')
ax.set_ylabel('Frekans (v)')
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# Sifirlanan bolgeleri kirmizi ile isaretle
for p in noise_peaks:
    circle = plt.Circle((p['col'], p['row']), radius=notch_radius, fill=False,
                         edgecolor='red', linewidth=1.5)
    ax.add_patch(circle)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "04_filtre_maskesi.png"), dpi=150, bbox_inches='tight')
plt.close()

# Filtrelenmis spektrum
fig, ax = plt.subplots(1, 1, figsize=(7, 7))
im = ax.imshow(filtered_log_magnitude, cmap='gray')
ax.set_title('Filtrelenmis Fourier Spektrumu log(1+|G(u,v)|)', fontsize=12, fontweight='bold')
ax.set_xlabel('Frekans (u)')
ax.set_ylabel('Frekans (v)')
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "05_filtrelenmis_spektrum.png"), dpi=150, bbox_inches='tight')
plt.close()


# Ters Fourier Donusumu ile Goruntunun Geri Olusturulmasi

# 1. ifftshift: Merkezlenmis spektrumu orijinal duzene dondur
G_unshifted = np.fft.ifftshift(G)

# 2. ifft2: Ters 2B Fourier donusumu
img_reconstructed = np.fft.ifft2(G_unshifted)

# 3. Reel kismi al (imajiner kisim sayisal yuvarlamadan dolayi ihmal edilebilir)
img_clean = np.real(img_reconstructed)

# 4. Normalizasyon: [0, 255] araligina getir
img_clean_normalized = img_clean.copy()
img_clean_normalized = np.clip(img_clean_normalized, 0, 255)
img_clean_uint8 = img_clean_normalized.astype(np.uint8)



# Kalite metrikleri
# MSE (Mean Squared Error) - gurultulu ve temizlenmis arasinda
mse = np.mean((gray.astype(np.float64) - img_clean_uint8.astype(np.float64))**2)
# Fark goruntusu
diff_img = np.abs(gray.astype(np.float64) - img_clean_uint8.astype(np.float64))



# Temizlenmis goruntu
fig, ax = plt.subplots(1, 1, figsize=(6, 6))
ax.imshow(img_clean_uint8, cmap='gray', vmin=0, vmax=255)
ax.set_title('Temizlenmis Goruntu', fontsize=12, fontweight='bold')
ax.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "06_temizlenmis_goruntu.png"), dpi=150, bbox_inches='tight')
plt.close()