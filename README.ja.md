# SEAMOON（シームーン）

**地球の地表から月面まで、ひとつながりの実物大プロシージャル空間を飛ぶ — Rust + WebAssembly + Raw WebGL2 フライトシミュレーター。**

🚀 **[GitHub Pages で今すぐ体験する → https://ahinore.github.io/seamoon/](https://ahinore.github.io/seamoon/)**

![Seamoon — 地球から月への自動飛行デモ（2.5倍速）](docs/seamoon-demo.gif)

*[▶ 等速フル動画を見る（40秒・720p）](docs/seamoon-demo.mp4)*

[English README](README.md)

Seamoon は、地球〜月系全体を継ぎ目のないひとつの空間として飛行できる実物大プロシージャル・フライトシミュレーターです。Three.js を一切使わず **Rust + WebAssembly + Raw WebGL2（GLSL ES 3.00）** でゼロから再実装しています。海・森・川・渓谷・都市・ボリューム雲が広がる地球の地表から飛び立ち、大気圏を抜けて地球全体を望み、384,400 km の宇宙空間を横断して、クレーターが刻まれた明るい月面へ水平に滑空着陸するまで —— ローディング画面もシーン切替も外部テクスチャも一切ありません。

---

## 主な特徴

- **実スケールのシームレス座標系。** 地球半径 `6,371 km`、月半径 `1,737 km`、実際の月軌道 `384,400 km` を単一の倍精度フローティング・オリジン（Rust 側 `f64` 物理＆LOD、GPU 側カメラ相対 `f32`）で表現。`EXT_clip_control` 反転Z（iOS Safari では自動ダイナミック Forward-Z フォールバック）により、地表 2 m から宇宙 40 万 km までジッターなしで描画します。
- **軽量・高速な Rust + WASM + Raw WebGL2 エンジン。** 地形・月面・四分木 LOD・飛行物理（`seamoon-core`）と GLSL ES 3.00 レンダラー（`seamoon-web`）を約 `103 kB`（gzip）の WASM ＋ 約 `9 kB` の TypeScript シェルに集約。`R11F_G11F_B10F` 32-bit HDR パイプラインとシングルパス Filmic AgX トーンマップを採用しています。
- **アポロ式 地球 ⇄ 月 全自動飛行（`P` キー / `月⇄地球` ボタン）。** ワンタップで4段階のシネマティック航行を実行します：
  1. 地球の地表・海・雲海を抜けて成層圏へ滑らかに上昇
  2. 出発天体の全体像を宇宙空間から一望
  3. 太陽側ベジェ軌道で 384,400 km を横断しつつ、着陸前にロール姿勢を水平へ事前整列
  4. 地平線を水平に保ったままアポロ式カーブ・グライドスロープで降下し、着陸に合わせて明るい半分が上側になった地球（または月）が画面中央へ昇るカメラワークで着陸
- **物理ベース大気・ボリューム雲・海中光学。** Hillaire 2020 多重散乱大気 LUT（透過率・多重散乱・スカイビュー）、低解像度ボリューメトリック積雲（ワンタップ ON/OFF 可）、多オクターブ海洋波、さらに海中に潜ると Beer–Lambert 減衰・コースティクス・スネルの窓が描画されます。
- **プロシージャル地表＆GPU インスタンシング。** 大陸・山脈・渓谷・斜面対応の河川・森林・3D プロシージャル都市をすべてノイズから決定論的に生成。木々とビル群は基準 LOD セルに固定し、わずか 2 ドローコールの `drawElementsInstanced` で描画します。
- **高精細な月面レゴリス＆多スケール・クレーター。** 地球から見える巨大盆地〜中規模クレーターから、着陸時の 5 オクターブ月面レゴリス粒子（`64 m` → `0.25 m` 砂粒・岩片・鉱物きらめき）および 3 オクターブ周期ボロノイ小クレーター（`256 m` / `32 m` / `6.4 m`）まで継ぎ目なく接続し、Hapke / Lommel–Seeliger 反射でシャープな陰影を描画します。
- **PC・スマホ（iPhone / Android）両対応。** フリー飛行（宇宙空間では自動水平 OFF の 6-DOF 自由視点）、クルーズ飛行モード（`C`）、地表を傾斜追従して走るバギーモード（`B`）、地表地形／宇宙切替 2D マップ（`M`）、スマホ向けデュアルサム・タッチ UI を搭載しています。

---

## 操作方法

### PC（キーボード＆マウス）

| 操作 | 機能 |
|---|---|
| キャンバスをクリック | マウス視点の取得／解放（`Esc` で解放） |
| `W` `A` `S` `D` / 矢印キー | 移動／機体ロール＆ピッチ（クルーズ）／前後進＆ステア（バギー） |
| `E`（`Space`） / `Q` | 局所真上方向への上昇／下降 |
| `Z` / `X` | ロール左／右回転（宇宙空間 6-DOF） |
| `Shift` / マウスホイール | 加速／速度倍率の調整 |
| `P` | **地球 ⇄ 月 自動飛行**の開始／解除 |
| `C` | **クルーズ飛行モード**切替 |
| `B` | **地表バギーモード**切替 |
| `L` | **自動水平化**の ON/OFF（高度 `25 km` 以上の宇宙空間では自動 OFF） |
| `T` / `[` `]` | 時間帯サイクル／太陽高度の調整 |
| `V` | 画質プリセット切替（`Low` / `Balanced` / `High`） |
| `M` | 2D 地表地形マップ／地球–月 宇宙マップ切替 |
| `H` | 詳細 HUD テレメトリ表示切替 |

### スマートフォン（iPhone / Android）

- **左親指バーチャルスティック**：移動／操縦
- **画面右側ドラッグ**：滑らかなカメラ視点操作
- **右下ボタン**：`↑ 上昇` / `↓ 下降`、`⚡ 加速`
- **右上クイックバー**：`月⇄地球`（自動飛行）、`クルーズ`、`バギー`、`雲`（ON/OFF）、`水平`（自動水平）、`時間`、`画質`、`地図`、`詳細`

---

## URL パラメータ

| パラメータ | 動作 |
|---|---|
| （なし） | 地球の地表から月を見上げる位置でスタート |
| `?mode=voyage` | 起動直後に地球 → 月の自動飛行を開始 |
| `?mode=cruise` | クルーズ飛行モードで開始 |
| `?mode=buggy` | 地表バギーモードで開始 |
| `?moon=1` | 明るい月面（地球が正面中央に見える位置）から直接スタート |
| `?lat=35.6&lon=139.7&alt=500` | 地球上の指定緯度・経度・高度（m）へスポーン |
| `?sunElev=15` | 初期の太陽高度（度）を指定 |
| `?touch=1` / `?touch=0` | スマホ用タッチ UI の強制 ON / OFF |
| `?revz=0` | Forward-Z パスを強制（iOS Safari フォールバック検証用） |

---

## アーキテクチャ

| パス | 役割 |
|---|---|
| `crates/seamoon-core/src/math.rs` | `f64`/`f32` ベクトル・クォータニオン・カメラ基底・反転Z / Forward-Z 投影 |
| `crates/seamoon-core/src/noise.rs` | 決定論的 3D FBM・リッジドノイズ |
| `crates/seamoon-core/src/terrain.rs` | 地球の標高・バイオーム・渓谷・斜面対応河川・森林＆都市マスク |
| `crates/seamoon-core/src/moon.rs` / `moon_orbit.rs` | 月面標高・多スケールクレーター・レゴリス色・軌道傾斜角 5.14° 公転 |
| `crates/seamoon-core/src/tiles.rs` / `lod.rs` | キューブスフィア四分木 LOD（Level `0..16`）・スカート・親子キャッシュ保護 |
| `crates/seamoon-core/src/flight.rs` | フリー 6-DOF・クルーズ・バギー・4段階アポロ式ベジェ自動飛行 |
| `crates/seamoon-core/src/scatter.rs` | 基準 L13 セル固定のプロシージャル森林・3D 都市インスタンス生成 |
| `crates/seamoon-web/src/shaders.rs` | 全 GLSL ES 3.00 シェーダー（地球・海・月・星空・雲・木・ビル・AgX） |
| `crates/seamoon-web/src/atmosphere.rs` | Hillaire 2020 透過率・多重散乱・スカイビュー LUT パス |
| `crates/seamoon-web/src/renderer.rs` | Raw WebGL2 `FrameUBO` HDR レンダラー・タイル構築予算管理・FBO パイプライン |
| `web/main.ts` / `web/navMap.ts` | 軽量 TypeScript シェル・PC/タッチ入力・HUD・2D 地表/宇宙マップ |

---

## ローカル開発・ビルド

必要なツール:
- **Rust**（`rustup target add wasm32-unknown-unknown`）
- **`wasm-bindgen-cli`**（`0.2.100`、`Cargo.lock` と一致するバージョン）
- **Node.js 20+**

```bash
git clone https://github.com/ahinore/seamoon.git
cd seamoon
npm install
npm run build:wasm
npm run dev
```

本番ビルド（`dist/` 出力）:

```bash
npm run build
npm run preview
```

---

## ライセンス

[MIT](LICENSE)
