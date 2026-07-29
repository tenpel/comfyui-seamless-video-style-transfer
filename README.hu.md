# comfyStyleTransfer — LCM / IPAdapter / ControlNet videó style transfer

ComfyUI workflow, ami egy fényképezett képsorozatot teljesen más anyagvilágba rendereli át
úgy, hogy az eredeti építészet, perspektíva és kameramozgás sértetlen marad.

4 falas projekcióhoz készült: a kimenet **X tengelyen varratmentesen tilingol**, vagyis minden
kocka bal és jobb széle illeszkedik, amikor a kép körbeér a termen.

> Ezzel a workflow-val készült a
> [**Liquid Horizons**](https://3dvideomapping.net/art/installation-art/2026-liquid-horizons-_en/) (2026)
> egyik jelenete — 360°-os loopolt panorámavetítés egy 4,2 × 4,2 m-es zárt térben,
> [kiállítva az F|X|R Médialaborban, Veszprémben](https://fixir.hu/exhibition/14).
> Úgy adom közre, ahogy volt, a ténylegesen használt beállításokkal.

*(English: [README.md](README.md))*

| Forráskocka | Stílus-referencia | Kimenet |
|---|---|---|
| [![Forráskocka — elhagyatott brutalista lépcsőház](stairway_seq_000000.jpg)](stairway_seq_000000.jpg) | [![Stílus-referencia — bio-organikus membrán oxigénbuborékokkal](neuronWithBubbles_ref.jpeg)](neuronWithBubbles_ref.jpeg) | [![Kimenet — a lépcsőház organikus szövetként újrarenderelve](stairway_brained_out.jpg)](stairway_brained_out.jpg) |
| elhagyatott brutalista lépcsőház — maga is AI render — 3840×2160 | bio-organikus membrán oxigénbuborékokkal, 2048×1143-ban közreadva (5504×3072-es eredetiből) | 3072×1728 |

A lépcsőház ívei, nyílásai és mélységi rétegzése túléli az átrenderelést — csak beton helyett
szövet lesz belőlük.

---

## 1. Mit csinál valójában

Ez **nem** egy magas denoise-ra állított img2img. Négy független rendszer szorítja meg a
rendert, mindegyik egy konkrét hibajelenség ellen:

| Rendszer | Node-ok | Mit old meg |
|---|---|---|
| **Struktúra-rögzítés** | MiDaS depth + LineArt → 2× ControlNet | megtartja a valódi geometriát, hogy az AI ne találjon ki új teret |
| **Stílus-injektálás** | IPAdapter (referenciakép) + szöveges prompt | azt az anyagot/palettát adja, amit prompttal nem lehet leírni |
| **Időbeli koherencia** | AnimateDiff (looped uniform context) | megszünteti a kockánkénti img2img villódzását |
| **Varratmentes tiling** | circular padding a modellen és a VAE-n, `x_only` | a bal/jobb szél illeszkedik körbevetítéshez |

Ezen felül egy **léptetős batch loader**, hogy egy 5000 kockás beállítás 64 kockánként
lerenderelhető legyen VRAM-túlcsordulás nélkül, és egy **képsorozat-mentő**, hogy az eredmény
kockákban maradjon (nincs videó-tömörítés, nincs generációs veszteség) a vágáshoz.

---

## 2. A pipeline sorrendben

```
PrimitiveInt(increment) ──► MathExpression "a * 64" ──► skip_first_frames
                                                             │
                    LoadVideosFromFolder (64 kocka, 1920×1080)
                                     │
                            ImageScale → 768×432
                       ┌─────────────┼──────────────┐
                       │             │              │
            MiDaS DepthMap    LineArt Prep      VAEEncode ──► latent
                       │             │                            │
              ControlNet depth  ControlNet canny                  │
               str 0.55         str 0.65                          │
               0.10 → 0.80      0.20 → 1.00                       │
                       └──────► conditioning ──────┐              │
                                                   ▼              ▼
  LoadImage(referencia) → PrepImageForClipVision → IPAdapterAdvanced (w 0.8)
                                                   │
    dreamshaper_8 + more_details LoRA ─────────────┤
                                                   ▼
                                    Apply Circular Padding (Model)
                                                   ▼
                          AnimateDiff mm_sd_v15_v2 + v2_lora_ZoomIn
                                                   ▼
                        KSampler  35 lépés · cfg 8.5 · dpmpp_2m/karras · denoise 0.90
                                                   ▼
                       CircularVAEDecode "x_only"  (+ Circular Padding VAE)
                                                   ▼
                             4x-UltraSharp upscale → 3072×1728
                                                   ▼
                          Image Save → output/styleTransfer/*.jpg
```

---

## 3. Miért került be minden egyes blokk

### 3.1 Léptetős loader (ezt szokták elrontani)

A `PrimitiveInt` **increment**-re van állítva. Az értéke a `MathExpression: a * 64`-en keresztül
megy a loader `skip_first_frames` bemenetére. A `frame_load_cap` **64**.

Vagyis minden **Queue** gombnyomásra a *következő* 64 kocka renderelődik:

| Queue # | PrimitiveInt | skip_first_frames | renderelt kockák |
|---|---|---|---|
| 1 | 0 | 0 | 0–63 |
| 2 | 1 | 64 | 64–127 |
| 3 | 2 | 128 | 128–191 |

**Auto Queue**-val kombinálva ez tetszőlegesen hosszú sorozaton végigmegy, állandó VRAM-mal.

> **Új sorozat előtt állítsd vissza a `PrimitiveInt`-et 0-ra**, különben csendben onnan folytatja,
> ahol az előző munka abbamaradt. Ha megváltoztatod a `frame_load_cap`-et, változtasd a `* 64`
> szorzót is — a kettőnek egyeznie kell, különben kihagysz vagy duplázol kockákat.

A loader végzi az első leskálázást is (1920×1080), majd az `ImageScale` viszi le a tényleges
renderfelbontásra, **768×432**-re. Az SD 1.5 512²-en tanult, így a 768×432 nagyjából a
legnagyobb 16:9-es kocka, amit még el lehet vinni, mielőtt a geometria ismétlődni kezd; a
felbontást a végén az upscaler hozza vissza.

### 3.2 Két ControlNet, szándékosan nem egyforma

| ControlNet | Preprocesszor | Erősség | start → end | Feladat |
|---|---|---|---|---|
| `control_v11f1p_sd15_depth` | MiDaS (bg_threshold 0.1, res 768) | **0.55** | 0.10 → 0.80 | tömeg, térbeli rétegzés, mi hol van a térben |
| `control_v11p_sd15_canny` | **LineArt** (res 768) | **0.65** | 0.20 → 1.00 | élek: lépcsőorrok, ívek kontúrja, nyílások |

Két döntés, amit érdemes átvenni:

- **A canny ControlNet LineArt-ot kap, nem Canny-t.** A Canny egy mohás, zajos betonfotón
  több ezer textúra-élt ad vissza, és a modell engedelmesen mindet megrajzolja — átrajzolt
  fotót kapsz. A LineArt tiszta szerkezeti kontúrokat ad és figyelmen kívül hagyja a
  felületi szemcsét, ami pont az, amire szükség van, ha a felületet úgyis lecseréljük.
- **Egyik sem 0.0-nál indul.** A depth 10 %-nál, a lineart 20 %-nál kapcsol be. Az első lépések
  szabadon maradnak, hogy a modell elköteleződhessen az *anyag* mellett, mielőtt rákényszerül
  a szerkezet. Ha mindkettőt 0-ról indítod, festett betont kapsz, nem szövetet.
- A depth **0.80-nál kilép**, így a mintavételezés utolsó 20 %-a kötetlen — az organikus
  részletek valójában ott alakulnak ki.

A `ScaledSoftControlNetWeights` (0.825) mindkét loadert táplálja. Ez a UNet blokkjai közt
felskálázza a ControlNet hatását ahelyett, hogy laposan alkalmazná — ez a fő védekezés az
„az AI átrajzolta a fotómat" hatás ellen.

### 3.3 IPAdapter — a tényleges style transfer

`ip-adapter-plus_sd15` + `CLIP-ViT-H-14`, súly **0.8**, `ease in-out`, `end_at 0.8`,
embeds scaling `V only`.

A szöveges prompt le tudja írni, hogy *mi* legyen (húsos ínak, Voronoi-sejtek, türkiz erek),
de nem tudja rögzíteni a pontos palettát, a buborékok csillanását, vagy azt, ahogy a membránok
elkapják a fényt. Ezt a referenciakép adja. A 0.8-as súly magas — ez a workflow stílus-vezérelt,
a prompt csak kormányoz.

Az `ease in-out` a mintavételezés közepén súlyozza jobban a referenciát, az elején és a végén
kevésbé — így nem harcol korán a ControlNetekkel, és nem mossa el a finom részleteket a végén.

A `PrepImageForClipVision` (LANCZOS, center crop, 0.01 élesítés) nem elhagyható — a CLIP Vision
224²-t akar, és ha nyers 5504×3072-t adsz neki rendes középre vágás nélkül, a referencia
nagy részét eldobod.

### 3.4 Varratmentes X tiling 4 falas projekcióhoz

Három node dolgozik együtt:

- `Apply Circular Padding Model` — a UNet konvolúcióit circular paddingre cseréli
- `Apply Circular Padding VAE` — ugyanez a VAE-n, hogy az encode/decode ne hozzon vissza varratot
- `CircularVAEDecode` `x_only`-val — a körbeérést a **vízszintes** tengelyre korlátozza

Csak vízszintesen, mert a kép négy falon ér körbe, de a padló és a mennyezet nem folytonos.
Ha az Y-t is bekapcsolod, látható elkenődés lesz ott, ahol a mennyezet próbál találkozni a padlóval.

**Mindkét padding node-nak aktívnak kell lennie** — ha csak a modellt patcheled, marad egy halvány
varrat, amit a VAE dekódolásnál visszahoz, és ezt nagyon nehéz észrevenni, amíg két méter
szélesen ki nem vetíted.

### 3.5 Mozgás

- `ADE_AnimateDiffLoaderWithContext` — `mm_sd_v15_v2.ckpt`, beta schedule
  `avg(sqrt_linear,linear)`, **motion_scale 0.8**
- `ADE_LoopedUniformContextOptions` — context length **16**, stride 1, **overlap 8**, fuse `flat`
- `ADE_AnimateDiffLoRALoader` — `v2_lora_ZoomIn.ckpt` **0.45**-ön

Az AnimateDiff itt nem a mozgást generálja — a forrásanyagban már van kameramozgás. A feladata
az **időbeli koherencia**: a 16 kockás kontextusablak 8 kocka átfedéssel azt jelenti, hogy minden
kocka a szomszédai ismeretében zajtalanodik, így a szövettextúrák ugyanazokhoz a felületekhez
tapadnak, ahelyett hogy forrnának.

A **motion_scale 0.8** (az alapértelmezett 1.0 alatt) szándékosan csillapítja az AnimateDiff
saját mozgását, hogy ne harcoljon a plate-ben már meglévő kameramozgással.

A **ZoomIn motion LoRA 0.45-ön** egy lassú befelé nyomást ad a forrás kameramozgás tetejére.
Ezen a súlyon finom — sodródás, nem zoom. Állítsd 0-ra, ha a forrásod már eleget mozog.

### 3.6 Sampler beállítások

`35 lépés · cfg 8.5 · dpmpp_2m · karras · denoise 0.90`

Fontos: a latent a forráskockák `VAEEncode`-jából jön, nem üres latentből — ez img2img.
A **denoise 0.90** meghagyja az eredeti kép 10 %-át, ami elég ahhoz, hogy a fény és a kontraszt
a plate-hez horgonyozzon, anélkül hogy a beton átütne.

A cfg 8.5 magas SD 1.5-höz, de két ControlNetet és egy IPAdaptert kell kompenzálnia, amelyek
mind más irányba húznak.

A `more_details` LoRA 0.6/0.6-on az alapmodellen ül — azért, mert a renderfelbontás (768×432)
alacsony, és a modellnek segítség kell olyan textúra előállításához, ami túléli a 4× upscale-t.

### 3.7 Kimenet

Az `Image Save` (WAS Node Suite) **számozott JPG szekvenciát** ír, 100-as minőségen,
5 jegyű számozással: `styleTransfer_00001.jpg`, `styleTransfer_00002.jpg`, …

Szándékosan kocka, nem videó:
- a batch loader adagokban állítja elő a beállítást; egy videó node egy csomó összefűzendő klipet adna
- nincs kockaközi tömörítés a vágás előtt
- egy elrontott adag újrarenderelhető és becserélhető anélkül, hogy a többihez hozzányúlnál

A `4x-UltraSharp` a mentés előtt fut, 768×432-ből **3072×1728**-at csinál.

---

## 4. Mi kell hozzá

### Custom node-ok

| Csomag | Mihez |
|---|---|
| [ComfyUI-AnimateDiff-Evolved](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved) | `ADE_AnimateDiffLoaderWithContext`, `ADE_LoopedUniformContextOptions`, `ADE_AnimateDiffLoRALoader` |
| [ComfyUI-Advanced-ControlNet](https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet) | `ControlNetLoaderAdvanced`, `ScaledSoftControlNetWeights` |
| [ComfyUI_IPAdapter_plus](https://github.com/cubiq/ComfyUI_IPAdapter_plus) | `IPAdapterAdvanced`, `IPAdapterModelLoader`, `PrepImageForClipVision` |
| [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux) | `MiDaS-DepthMapPreprocessor`, `LineArtPreprocessor` |
| [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) | `LoadVideosFromFolder`, `ImageUpscaleWithModelBatched` |
| [comfyui-pytorch360convert](https://github.com/ProGamerGov/comfyui-pytorch360convert) | `Apply Circular Padding Model`, `Apply Circular Padding VAE` |
| [ComfyUI-seamless-tiling](https://github.com/spinagon/ComfyUI-seamless-tiling) | `CircularVAEDecode` |
| [WAS Node Suite](https://github.com/WASasquatch/was-node-suite-comfyui) | `Image Save` |
| [ComfyUI-Custom-Scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts) | `MathExpression\|pysssss` |

### Modellek

| Mappa | Fájl |
|---|---|
| `models/checkpoints/SD1.5/` | `dreamshaper_8.safetensors` |
| `models/vae/` | `vae-ft-mse-840000-ema-pruned.safetensors` |
| `models/controlnet/` | `control_v11f1p_sd15_depth.pth` |
| `models/controlnet/` | `control_v11p_sd15_canny.pth` |
| `models/animatediff_models/` | `mm_sd_v15_v2.ckpt` |
| `models/animatediff_motion_lora/` | `v2_lora_ZoomIn.ckpt` |
| `models/loras/` | `more_details.safetensors` |
| `models/ipadapter/` | `ip-adapter-plus_sd15.safetensors` |
| `models/clip_vision/` | `CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors` |
| `models/upscale_models/` | `4x-UltraSharp.safetensors` |

A MiDaS preprocesszor az első futáskor letölti a saját súlyait.

> A checkpoint útvonala a workflow-ban `SD1.5\dreamshaper_8.safetensors` — vagyis egy `SD1.5`
> almappát vár a `models/checkpoints/`-on belül. Vagy hozd létre, vagy válaszd ki újra a
> checkpointot a node-ban.

---

## 5. Telepítés

```
ComfyUI/
├── input/
│   ├── stairway_seq/                   <- a forráskockáid (jpg vagy png, számozva)
│   └── neuronWithBubbles_ref.jpeg      <- a stílus-referencia
└── output/
    └── styleTransfer/                  <- az első mentéskor jön létre
```

A workflow-ban minden útvonal **a ComfyUI gyökeréhez relatív**, így bármelyik gépen betölthető
és futtatható szerkesztés nélkül. Ha a te `LoadVideosFromFolder` buildod abszolút útvonalat
követel, írd át az `input/stairway_seq`-et teljes útvonalra — ez az egyetlen node, aminél
ez előfordulhat.

---

## 6. Futtatás

1. Másold a forráskockákat a `ComfyUI/input/stairway_seq/` mappába.
2. Töltsd be az `LCM_ip_ctrl_transfer.json`-t.
3. Állítsd a `PrimitiveInt`-et **0**-ra.
4. Queue egyszer. Nézd meg az első 64 kockát, mielőtt az egész beállításra rákötelezel.
5. Jó? Kapcsold be az **Auto Queue**-t, és hagyd végigmenni a sorozaton.
6. A következő beállítás előtt állítsd vissza a `PrimitiveInt`-et 0-ra.

**Először csinálj lookdev kört.** Hidald ki a léptetést, állítsd a `frame_load_cap`-et 16-ra, és
addig iterálj a prompton / IPAdapter súlyon / denoise-on, amíg egy 16 kockás adag jól nem néz ki.
Egy teljes beállítást nem akarsz a 3000. kockánál rájönni, hogy rossz beállításokkal ment.

---

## 7. Mit érdemes hangolni

| Paraméter | Node | Érték | Hatás |
|---|---|---|---|
| `denoise` | KSampler | 0.90 | ↓ többet tart meg az eredeti fotóból, ↑ többet talál ki. ~0.75 alatt átüt a beton. |
| `weight` | IPAdapterAdvanced | 0.80 | mennyire a referenciakép vezeti a látványt. 0.5–0.6-nál a prompt veszi át. |
| `strength` | ControlNet (depth) | 0.55 | ↑ keményebben rögzíti a tömeget, ↓ hagyja megolvadni a geometriát |
| `strength` | ControlNet (lineart) | 0.65 | ↑ megőrzi az éleket, ↓ organikus masszává lágyítja az építészetet |
| `start_percent` | mindkét ControlNet | 0.10 / 0.20 | ↑ több szabadságot ad a stílusnak korán — a leghatásosabb egyetlen szabályzó |
| `motion_scale` | AnimateDiff | 0.80 | ↑ önállóbb mozgás, ↓ szorosabban követi a plate-et |
| `strength` | ZoomIn motion LoRA | 0.45 | a lassú befelé sodródás. 0 = kikapcsolva. |
| `context_length` / `overlap` | LoopedUniformContext | 16 / 8 | ↑ átfedés = simább, de lassabb; a 8/16 a szokásos optimum |
| `frame_load_cap` + `a * N` | loader + MathExpression | 64 | adagméret — **egyezniük kell** |

---

## 8. Prompt-variációk

Négy `Note` node őrzi a kipróbált prompt-változatokat. Az aktív az **oxigénbuborékos** verzió;
a többi azért maradt bent, mert érdemben más eredményt ad:

- **alap** — húsos ínak, Zaha Hadid-féle folyékony építészet, Voronoi sejtminta, fém
  datakábelek, türkiz erek, ködös kék üresség, dreamcore / Y2K szürrealizmus
- **makró** — közeli biológiai textúra felé tol, subsurface scattering, matt, nem világító bio-hardver
- **oxigénbuborékok** *(aktív)* — irizáló, áttetsző buborékokat ad a szövetbe zárva, kromatikus
  aberráció, prizmatikus tükröződések

Visszatérő negatívok: `grainy, noise, grit, dots, dither, low-res textures` (1.5) és
`glow, neon, vibrant lights` (1.4). Az anti-glow súly számít — az SD 1.5 mindent, amit
„organikus hálózatnak" nevezel, képernyővédőként fog megvilágítani, ha nem nyomod el aktívan.

---

## 9. Hibakeresés

| Tünet | Ok | Megoldás |
|---|---|---|
| Átrajzolt fotónak néz ki | túl erős ControlNetek, vagy 0.0-ról indulnak | emeld a `start_percent`-et, csökkentsd a lineart erősséget |
| A textúrák forrnak / villognak | túl rövid AnimateDiff kontextus vagy kicsi átfedés | emeld az átfedést 8+-ra, ellenőrizd, hogy tényleg betöltött a motion modell |
| Látható függőleges varrat körbevetítve | csak az egyik circular padding node aktív | az `Apply Circular Padding Model` **és** a `VAE` is kell |
| Kockák kimaradnak vagy duplázódnak | `frame_load_cap` ≠ MathExpression szorzó | tedd egyformára őket |
| A második futás a sorozat közepén indul | a `PrimitiveInt` nincs visszaállítva | állítsd vissza 0-ra |
| Minden neonként világít | az SD 1.5 alapviselkedése organikus promptokra | tartsd fent az anti-glow negatív súlyokat |
| OOM | 64 kockás adag 768×432-n komoly VRAM-ot eszik | csökkentsd a `frame_load_cap`-et **és** a szorzót együtt |

---

## 10. Licenc

- **Workflow és dokumentáció** — MIT. Használd, alakítsd, add ki kereskedelmileg is, attribúció nem kötelező (de jólesik).
- **Példaképek** (`stairway_seq_000000.jpg`, `neuronWithBubbles_ref.jpeg`, `stairway_brained_out.jpg`) — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Megoszthatók és átdolgozhatók, forrásmegjelöléssel.
- **A workflow által hivatkozott modellek, LoRA-k és custom node-ok** egyik licenc alá **sem** tartoznak — mindegyiknek saját feltételei vannak. Kereskedelmi felhasználás előtt nézd meg őket.

A teljes szöveg: [LICENSE](LICENSE).

---

## 11. Megjegyzések

ComfyUI 0.3.14 / frontend 0.6.0, RTX 4090 alatt készült és renderelt.
Nagyjából 20 GB VRAM 64 kocka × 768×432 mellett.

A mentőn be van kapcsolva az `embed_workflow`, így minden kimeneti JPG hordozza a gráfot, ami
előállította — húzz be egyet a ComfyUI-ba, és visszakapod a pontos beállításokat.
